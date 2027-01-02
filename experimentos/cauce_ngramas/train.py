"""Entrena Cauce + Engram o Cauce + N-gram PLE en una GPU con el prefijo oficial de MiniGolfo."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_cauce_ngramas import CauceNgramConfig, CauceNgramLM, build_canon_table
from optim import Optim

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
T = 1000


def plan():
    batch = 25
    steps = 500000 // batch
    return batch, steps, {steps * p // 100: p for p in (10, 25, 50, 75, 100)}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows():
    p = hf_hub_download(DATA, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REV)
    if digest(p) != "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766":
        raise ValueError("Parquet incorrecto")
    col = pq.read_table(p, columns=["tokens"]).column(0).combine_chunks()
    return torch.from_numpy(col.flatten().to_numpy().reshape(500000, T + 1).astype("int32"))


def configuration(modo):
    if modo == "engram":
        return CauceNgramConfig(
            ngram_mode="engram",
            intermediate_size=1920,
            bigram_buckets=(49157, 49169),
            trigram_buckets=(49171, 49177),
            ngram_head_dim=32,
            engram_layers=(1, 5),
        )
    if modo == "ple":
        return CauceNgramConfig(
            ngram_mode="ple",
            intermediate_size=1920,
            bigram_buckets=(49157, 49169),
            trigram_buckets=(49171, 49177),
            ngram_head_dim=24,
            ple_dim=48,
        )
    raise ValueError(f"Modo desconocido: {modo}")


def budget(model, opt):
    c = model.config
    n = sum(p.numel() for p in model.parameters())
    batch, steps, _ = plan()
    tokens = batch * T * steps
    attn = (T + 1) * c.hidden_size * c.num_hidden_layers + T * c.pointer
    lookup = (0 if c.tie_word_embeddings else model.tokens.weight.numel()) + sum(
        p.numel() for p in model.ngram_mem.parameters()
    )
    sparse = [l for l in model.layers if l.router is not None]
    router = sum(l.router.weight.numel() for l in sparse)
    active = n - sum(2 * (len(l.expand) - 1) * l.up.weight.numel() for l in sparse)
    parts = dict(
        modelo=6 * (active - lookup - router) * tokens,
        atencion=6 * attn * tokens,
        muon=opt.flops() * steps,
        router=6 * router * tokens,
        ema=3 * n * steps,
        indices=48 * tokens,
    )
    if max(6 * active * tokens, sum(parts.values())) > 3 * 10 ** 17 or tokens > 500_000_000:
        raise ValueError(
            f"Fuera del presupuesto de MiniGolfo: 6ND={6 * active * tokens:.3e}, flops={sum(parts.values()):.3e}"
        )
    return dict(
        parametros=n,
        activos=active,
        tokens=tokens,
        flops_6nd=6 * active * tokens,
        flops=sum(parts.values()),
        desglose=parts,
    )


def train(out, modo, seed, micro, stop, compile_blocks):
    batch_size, steps, cuts = plan()
    stop = steps if stop is None else stop
    if micro < 1 or batch_size % micro or not 1 <= stop <= steps:
        raise ValueError("Microlote o paso final inválido")
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )
    canon = build_canon_table(TOKENIZER, vocab_size=16384, eos_token_id=1, bos_token_id=0)
    data = rows()
    torch.manual_seed(seed)
    net = CauceNgramLM(configuration(modo)).cuda().train()
    net.ngram_mem.set_canon_table(canon)
    # Solo los parámetros flotantes entran en EMA; canon_table (buffer entero) se copia tal cual
    ema_keys = [k for k, v in net.state_dict().items() if v.is_floating_point()]
    ema = {k: net.state_dict()[k].clone() for k in ema_keys}
    opt = Optim(net, batch_size)
    cfg = dict(
        modo=modo,
        semilla=seed,
        lote=batch_size,
        micro=micro,
        contexto=T,
        pasos=steps,
        compilar=compile_blocks,
        dataset=DATA,
        revision=REV,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py", "modeling_cauce_ngramas.py", "optim.py")},
        **budget(net, opt),
    )
    out.mkdir(exist_ok=True, parents=True)
    resume, log = out / "resume.pt", out / "log.jsonl"
    start, elapsed = 0, 0.0
    if (out / "resumen.json").exists():
        raise FileExistsError("La ejecución ya terminó")
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["cfg"] != cfg:
            raise ValueError("Reanudación incompatible")
        net.load_state_dict(saved["model"])
        ema = {k: v.cuda() for k, v in saved["ema"].items()}
        opt.adam.load_state_dict(saved["adam"])
        for dst, src in zip(opt.buffers, saved["muon"], strict=True):
            dst.copy_(src)
        start, elapsed = saved["step"], saved["elapsed"]
        del saved
    if log.exists() and log.stat().st_size and json.loads(log.read_text().splitlines()[-1])["paso"] != start:
        raise ValueError("El registro no termina en el paso de reanudación")
    if start >= stop:
        raise ValueError("El paso final debe ser posterior al guardado")
    if compile_blocks:
        for layer in net.layers:
            layer.compile(dynamic=False)
    print(json.dumps(cfg), flush=True)
    (out / "receta.json").write_text(json.dumps(cfg, indent=2))
    t0 = time.monotonic() - elapsed
    ema_vals = [ema[k] for k in ema_keys]
    with log.open("a", buffering=1) as stream:
        for i in range(start, stop):
            step = i + 1
            net.zero_grad(set_to_none=True)
            loss = torch.zeros((), device="cuda")
            for chunk in data[i * batch_size : step * batch_size].split(micro):
                batch = chunk.to("cuda", dtype=torch.long, non_blocking=True)
                with torch.autocast("cuda", torch.bfloat16):
                    part = net.objective(batch[:, :-1], batch[:, 1:]) * (micro / batch_size)
                part.backward()
                loss += part.detach()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)
            sd = net.state_dict()
            torch._foreach_lerp_(ema_vals, [sd[k] for k in ema_keys], max(1 / step, 0.005))
            if step <= 3 or step % 25 == 0 or step in cuts or step == stop:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                rec = dict(
                    paso=step,
                    tokens=step * batch_size * T,
                    perdida=loss.item(),
                    grad=grad.item(),
                    lr=lr,
                    segundos=elapsed,
                    vram_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                )
                line = json.dumps(rec, allow_nan=False)
                print(line, file=stream)
                print(line, flush=True)
            if step in cuts or step == stop:
                name = f"ck_{cuts[step]:03d}" if step in cuts else f"prueba_{step}"
                tmp = out / (name + ".tmp")
                save_sd = {**sd, **ema}
                net.save_pretrained(tmp, state_dict=save_sd)
                tok.save_pretrained(tmp)
                tmp.rename(out / name)
                if step != steps:
                    torch.save(
                        dict(
                            cfg=cfg,
                            step=step,
                            elapsed=elapsed,
                            model=sd,
                            ema=ema,
                            adam=opt.adam.state_dict(),
                            muon=opt.buffers,
                        ),
                        out / "resume.tmp",
                    )
                    (out / "resume.tmp").replace(resume)
                print("checkpoint", name, flush=True)
    if stop == steps and start < stop:
        summary = dict(
            **cfg,
            segundos=elapsed,
            horas_gpu=elapsed / 3600,
            tokens_por_s=round(cfg["tokens"] / elapsed),
            vram_max_gib=max(json.loads(line)["vram_gib"] for line in log.read_text().splitlines()),
        )
        (out / "resumen.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=("engram", "ple"), required=True)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--micro", type=int, default=25)
    ap.add_argument("--hasta", type=int)
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--sin-compilar", action="store_true")
    args = ap.parse_args()
    out_dir = args.salida or ROOT / f"resultados/cauce_{args.modo}/s{args.semilla}"
    train(out_dir, args.modo, args.semilla, args.micro, args.hasta, not args.sin_compilar)
