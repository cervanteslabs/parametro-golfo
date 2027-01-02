#!/usr/bin/env python3
import argparse
import contextlib
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

from configuration_dpcnet import DPCNetHybridConfig
from modeling_dpcnet import DPCNetHybridForCausalLM

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOK_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
STAGES = {
    "minigolfo": {"tokens": 499_968_000, "ficheros": 1, "flops_max": 3.0e17},
    "golfo": {"tokens": 1_999_872_000, "ficheros": 4, "flops_max": 1.2e18},
}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 64, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 8e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.10
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def unique_param_count(model):
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total


def exact_flops_per_token(cfg: DPCNetHybridConfig, n_params: int, ctx=CTX):
    n_attn = len(cfg.attn_layers)
    n_dpc = cfg.num_hidden_layers - n_attn
    d, h = cfg.hidden_size, cfg.num_attention_heads
    h_a, p = 3 * h // 4, d // h
    # FLOPs/tok = 6*N + 3*L_dpc*(conv1d + R=2 WY + PKM) + 3*L_attn*(2*ctx*d causal QK^T + AV)
    conv_fwd = 2 * 4 * (h_a * 5 * p)
    wy_fwd = h_a * (2 * 64 * 64 * 64 + 2 * 32 * 64 * 64 + 131072 + 6 * 32 * 64 * 64) / 32.0
    pkm_fwd = 2 * 2 * 64 * (d // 2) + 2 * 32 * d + 8 * d
    attn_fwd = 2.0 * ctx * d
    extra = 3.0 * (n_dpc * (conv_fwd + wy_fwd + pkm_fwd) + n_attn * attn_fwd)
    return 6 * n_params, int(round(6 * n_params + extra))


def load_rows(stage, cache_dir: Path | None = None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    n_files = STAGES[stage]["ficheros"]
    width = CTX + 1
    if cache_dir is not None:
        bin_path = cache_dir / f"{stage}_rows.u16.bin"
    else:
        bin_path = None
    parquets = [
        Path(hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION))
        for i in range(n_files)
    ]
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parquets)
    if bin_path is None:
        bin_path = parquets[0].parent / f"{stage}_rows.u16.bin"
    expected_bytes = total_rows * width * 2
    if not (bin_path.exists() and bin_path.stat().st_size == expected_bytes):
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = bin_path.with_suffix(".tmp")
        mm = np.memmap(tmp, dtype=np.uint16, mode="w+", shape=(total_rows, width))
        off = 0
        for p in parquets:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                col = pf.read_row_group(rg, columns=["tokens"]).column("tokens").combine_chunks()
                arr = col.flatten().to_numpy(zero_copy_only=False)
                rows_rg = len(arr) // width
                mm[off : off + rows_rg] = arr.reshape(rows_rg, width).astype(np.uint16, copy=False)
                off += rows_rg
                del col, arr
        assert off == total_rows
        mm.flush()
        del mm
        os.replace(tmp, bin_path)
    return np.memmap(bin_path, dtype=np.uint16, mode="r", shape=(total_rows, width))


def lr_at(step, total, peak_lr=LR):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return peak_lr * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return peak_lr * (FLOOR + (1.0 - FLOOR) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0))))


def save_hf(model: DPCNetHybridForCausalLM, out_dir: Path):
    tok_path = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    assert hashlib.sha256(tok_path.read_bytes()).hexdigest() == TOK_SHA256
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


def export_checkpoint(ck_path: Path, out_dir: Path, fast_tc=True):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    cfg = DPCNetHybridConfig(
        vocab_size=c["vocab"],
        hidden_size=c["d"],
        num_hidden_layers=c["layers"],
        num_attention_heads=c["heads"],
        num_key_value_heads=c["kv_heads"],
        intermediate_size=c["ff"],
        attn_layers=c["attn_layers"],
        max_position_embeddings=CTX,
        fast_tc=fast_tc,
    )
    model = DPCNetHybridForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    model.tie_weights()
    save_hf(model, out_dir)
    print(f"Exported HF checkpoint to {out_dir} ({unique_param_count(model):,} params)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, default=ROOT / "resultados" / "dpcnet_5to1")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--pasos", type=int, default=0)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--no-fast-tc", dest="fast_tc", action="store_false", default=True)
    ap.add_argument("--export-ck", type=Path, default=None)
    args = ap.parse_args()

    if args.export_ck is not None:
        export_checkpoint(args.export_ck, args.salida, fast_tc=args.fast_tc)
        return

    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0

    device = torch.device("cuda", local)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    torch.manual_seed(args.semilla)
    torch.cuda.manual_seed_all(args.semilla)
    torch.set_float32_matmul_precision("high")

    total_steps = args.pasos if args.pasos > 0 else STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    rows = load_rows(args.etapa, args.cache_dir)
    assert len(rows) >= total_steps * BATCH

    cfg = DPCNetHybridConfig(fast_tc=args.fast_tc)
    model = DPCNetHybridForCausalLM(cfg).to(device)
    model.reset_residual_projections()
    n_params = unique_param_count(model)
    f6_tok, fall_tok = exact_flops_per_token(cfg, n_params)
    total_tokens = total_steps * BATCH * CTX
    flops_6nd = f6_tok * total_tokens
    flops_all = fall_tok * total_tokens
    if args.pasos == 0:
        assert flops_all <= STAGES[args.etapa]["flops_max"], f"FLOPs exceeded: {flops_all:.3e}"

    forward = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local]) if world > 1 else model

    decay, nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and not name.endswith(("centroids", "conv.weight")):
            decay.append(p)
        else:
            nodecay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": nodecay, "weight_decay": 0.0}],
        lr=args.lr, betas=BETAS, fused=True,
    )

    out = args.salida
    start_step, elapsed = 0, 0.0
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    resume_path = out / "resume.pt"
    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step, elapsed = ck["step"], ck["elapsed"]

    cuts = {round(total_steps * f): round(f * 100) for f in CHECKPOINTS}
    if total_steps not in cuts:
        cuts[total_steps] = 100

    assert BATCH % (world * args.microbatch) == 0
    local_batch = BATCH // world
    n_mb = local_batch // args.microbatch
    log_f = open(out / "log.jsonl", "a", encoding="utf-8") if main_rank else None
    t0 = mark = time.perf_counter()
    win_loss = torch.zeros((), device=device)
    win_steps = 0

    for step in range(start_step, total_steps):
        lr = lr_at(step, total_steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)

        row_base = step * BATCH + local * local_batch
        batch_np = rows[row_base : row_base + local_batch]
        for m in range(n_mb):
            sl = batch_np[m * args.microbatch : (m + 1) * args.microbatch]
            chunk = torch.from_numpy(sl.astype(np.int64)).to(device, non_blocking=True)
            sync_ctx = forward.no_sync() if (world > 1 and m < n_mb - 1) else contextlib.nullcontext()
            with sync_ctx, torch.autocast("cuda", dtype=amp_dtype):
                logits = forward(input_ids=chunk[:, :-1]).logits
                loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
            scaler.scale(loss / n_mb).backward()
            win_loss += loss.detach() / n_mb

        scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP).item())
        scaler.step(opt)
        scaler.update()

        done = step + 1
        win_steps += 1
        if main_rank and (done % 50 == 0 or done == total_steps):
            mean_loss = float(win_loss.item() / win_steps)
            dt = max(time.perf_counter() - mark, 1e-6)
            rec = dict(paso=done, tokens=done * BATCH * CTX, perdida=round(mean_loss, 4), grad_norm=round(grad_norm, 3), lr=round(lr, 7), tokens_por_s=round(win_steps * BATCH * CTX / dt))
            print(json.dumps(rec), file=log_f, flush=True)
            print(json.dumps(rec), flush=True)
            win_loss.zero_()
            win_steps = 0
            mark = time.perf_counter()

        if main_rank and done in cuts:
            pct = cuts[done]
            save_hf(model, out / f"ck_{pct:03d}")
            tmp = resume_path.with_suffix(".tmp")
            torch.save(dict(step=done, elapsed=elapsed + time.perf_counter() - t0, model=model.state_dict(), opt=opt.state_dict()), tmp)
            os.replace(tmp, resume_path)

    if main_rank:
        log_f.close()
        seconds = elapsed + time.perf_counter() - t0
        summary = dict(
            arquitectura="DPCNet-5:1-Hybrid (10 DPCNet + 2 Softmax GQA-4)",
            etapa=args.etapa,
            parcial=args.pasos > 0,
            semilla=args.semilla,
            parametros=n_params,
            tokens=total_tokens,
            flops_6nd=flops_6nd,
            flops_exact_all_ops=flops_all,
            gpus=world,
            gpu=torch.cuda.get_device_name(device),
            segundos=round(seconds),
            horas_gpu=round(seconds * world / 3600.0, 2),
            tokens_por_s=round(total_tokens / max(seconds, 1e-6)),
            vram_max_gb=round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
            dataset=DATASET,
            revision=REVISION,
            torch=torch.__version__,
        )
        (out / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
