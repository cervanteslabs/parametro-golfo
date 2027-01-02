"""Entrenador Golfo-Titán v3 para NVIDIA GB10 (Opciones A @ 1.920 M y C @ 500 M estrictos).

Mejoras respecto a v2:
- Ponderación byte-alineada calibrada con `r_l` real medido sobre el corpus de entrenamiento
  (ES 4,360 / CA 3,735 / GL 4,358 / EU 3,642 bytes/token) en vez de FLORES.
- AdEMAMix + NorMuon Polar Express 5-step (con toggle --no-ademamix y --ademamix-auto-beta3 para pilotos).
- Auditoría dual exacta (6ND + FlopCounterMode MATH forzando F.linear en expertos) con tope 295 PF.
- Exportación HF autocontenida en FP32 (EMA + SWA cola) verificando ratio de buffers persistentes < 0,1 %.
- Proxy dev multi-shard (soporta [120000:130000) en shard 0 y [1920000:2000000) en shard 3!).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

from .corpus_v3 import (
    CACHE_DIR_DEFAULT,
    DATASET,
    LANGS,
    LANG_P,
    LANG_Q,
    LOCK_FILE,
    REVISION,
    ContiguousCorpus,
)
from .modeling_v3 import GolfoTitanLM
from .optim_v3 import TitanOptim
from .presets_v3 import (
    MINIGOLFO_CAP,
    SAFETY_CAP,
    SEQ_LEN,
    TITAN_PRESETS,
    audit_flops_live_v3,
    build_titan_preset,
    static_budget_v3,
)
from .vocab_v3 import OFFICIAL_TOKENIZER, OFFICIAL_TOKENIZER_SHA256, ROOT, build_vocab_maps_v3, sha256_file

HERE = Path(__file__).resolve().parent
# Bytes/token reales medidos sobre 20.000 filas del shard 0 de entrenamiento (Ronda 4)
LANG_R_CORPUS = {"es": 4.360, "ca": 3.735, "gl": 4.358, "eu": 3.642}


def compute_global_row_weights_v3(
    lids: np.ndarray,
    wiki: np.ndarray,
    lang_alpha: float,
    byte_lang_beta: float,
    wiki_boost: float,
    gamma: float = 1.0,
) -> np.ndarray:
    lw = np.array(
        [
            (((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R_CORPUS["es"] / LANG_R_CORPUS[l]) ** byte_lang_beta)) ** gamma
            for l in LANGS
        ],
        dtype=np.float64,
    )
    rw = lw[lids]
    if wiki_boost != 1.0:
        rw = rw * np.where(wiki > 0, float(wiki_boost), 1.0)
    rw = rw / max(1e-12, float(rw.mean()))
    return rw.astype(np.float32)


def compute_wrouter_weights_v3(lids: np.ndarray) -> np.ndarray:
    """Pesos de balanceo MoE por idioma desde el paso 0 (40/20/20/20 × byte^0.35), normalizados a media 1,0."""
    bw = np.array(
        [(LANG_Q[l] / LANG_P[l]) * ((LANG_R_CORPUS["es"] / LANG_R_CORPUS[l]) ** 0.35) for l in LANGS],
        dtype=np.float64,
    )
    rw = bw[lids]
    rw = rw / max(1e-12, float(rw.mean()))
    return rw.astype(np.float32)


def export_hf_v3(net: GolfoTitanLM, state_dict: dict, dest: Path):
    """Exporta un checkpoint HF autocontenido en FP32 con tokenizador oficial exacto."""
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(OFFICIAL_TOKENIZER),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )
    fp32_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in state_dict.items()}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / dest.name
        net.save_pretrained(folder, state_dict=fp32_sd, safe_serialization=True)
        tok.save_pretrained(folder)
        shutil.copyfile(OFFICIAL_TOKENIZER, folder / "tokenizer.json")
        shutil.copyfile(HERE / "modeling_v3.py", folder / "modeling_v3.py")
        cfg_p = folder / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["architectures"] = ["GolfoTitanLM"]
        cfg["dtype"] = "float32"
        cfg["auto_map"] = {
            "AutoConfig": "modeling_v3.TitanConfig",
            "AutoModelForCausalLM": "modeling_v3.GolfoTitanLM",
        }
        cfg_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if dest.exists():
            dest.rename(dest.parent / f"respaldo-{dest.name}-{time.time_ns()}")
        folder.rename(dest)


def save_resume_v3(path: Path, net: GolfoTitanLM, opt: TitanOptim, ema: dict, swa: dict | None, meta: dict):
    save_swa = swa is not None and int(meta.get("swa_n", 0)) > 0
    payload = dict(
        meta,
        model={k: v.detach().cpu() for k, v in net.state_dict().items()},
        ema={k: v.detach().cpu() for k, v in ema.items()},
        swa=({k: v.detach().cpu() for k, v in swa.items()} if save_swa else None),
        opt=opt.state_dict(),
        rng=torch.get_rng_state(),
    )
    if next(net.parameters()).is_cuda:
        payload["cuda_rng"] = torch.cuda.get_rng_state()
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_resume_v3(path: Path, net: GolfoTitanLM, opt: TitanOptim, device: str):
    state = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(state.pop("model"), strict=True)
    ema = {k: v.to(device) for k, v in state.pop("ema").items()}
    raw_swa = state.pop("swa", None)
    swa = ({k: v.to(device) for k, v in raw_swa.items()} if raw_swa is not None else None)
    opt.load_state_dict(state.pop("opt"), device=device)
    torch.set_rng_state(state.pop("rng"))
    if device.startswith("cuda") and "cuda_rng" in state:
        torch.cuda.set_rng_state(state.pop("cuda_rng"))
    return ema, swa, state


@torch.no_grad()
def eval_dev_proxy_v3(
    net: GolfoTitanLM,
    eval_sd: dict,
    corpus: ContiguousCorpus,
    byte_lengths: np.ndarray,
    start_row: int,
    end_row: int,
    device: str,
    batch_size: int = 32,
    ce_fn=None,
    compile_eval: bool = False,
    eval_fn=None,
) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(eval_sd, strict=True)
    net.eval()
    if eval_fn is None:
        eval_fn = torch.compile(net.objective, dynamic=False) if (compile_eval and device.startswith("cuda")) else net.objective

    n = end_row - start_row
    nll_sums = np.zeros(n, dtype=np.float64)
    byte_sums = np.zeros(n, dtype=np.float64)
    lids = corpus.lids[start_row:end_row]
    wiki = corpus.wiki[start_row:end_row]

    for pos in range(0, n, batch_size):
        stop = min(n, pos + batch_size)
        rows = corpus.slice_rows(start_row + pos, start_row + stop)
        m = stop - pos
        if compile_eval and m < batch_size:
            pad = np.repeat(rows[-1:], batch_size - m, axis=0)
            rows_in = np.concatenate([rows, pad], axis=0)
        else:
            rows_in = rows
        b_tok = torch.from_numpy(rows_in).to(device, dtype=torch.long)
        x_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16, enabled=device.startswith("cuda")):
            _, tok_nll = eval_fn(x_in, y_tg, ce_fn=ce_fn)
        valid = rows[:, 1:] > 1
        nll_np = tok_nll[:m].float().cpu().numpy()
        nll_sums[pos:stop] = (nll_np * valid).sum(axis=1)
        byte_sums[pos:stop] = byte_lengths[rows[:, 1:]].sum(axis=1)

    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    by_lang, by_wiki, by_web = {}, {}, {}
    for i, lang in enumerate(LANGS):
        m_all = lids == i
        m_wk = m_all & (wiki > 0)
        m_wb = m_all & (wiki == 0)
        by_lang[lang] = float(nll_sums[m_all].sum() / (ln2 * max(1.0, byte_sums[m_all].sum())))
        by_wiki[lang] = float(nll_sums[m_wk].sum() / (ln2 * max(1.0, byte_sums[m_wk].sum()))) if m_wk.any() else None
        by_web[lang] = float(nll_sums[m_wb].sum() / (ln2 * max(1.0, byte_sums[m_wb].sum()))) if m_wb.any() else None

    weighted_all = sum(LANG_Q[l] * by_lang[l] for l in LANGS)
    weighted_wiki = sum(LANG_Q[l] * by_wiki[l] for l in LANGS) if all(by_wiki[l] is not None for l in LANGS) else None
    weighted_web = sum(LANG_Q[l] * by_web[l] for l in LANGS) if all(by_web[l] is not None for l in LANGS) else None
    weighted_proxy = (
        0.80 * weighted_wiki + 0.20 * weighted_web
        if weighted_wiki is not None and weighted_web is not None
        else weighted_all
    )
    return {
        "rows": [start_row, end_row],
        "weighted_all": round(weighted_all, 6),
        "weighted_wiki": round(weighted_wiki, 6) if weighted_wiki is not None else None,
        "weighted_web": round(weighted_web, 6) if weighted_web is not None else None,
        "weighted_proxy_80w": round(weighted_proxy, 6),
        "by_lang": {k: round(v, 6) for k, v in by_lang.items()},
        "by_wiki": {k: round(v, 6) if v is not None else None for k, v in by_wiki.items()},
        "by_web": {k: round(v, 6) if v is not None else None for k, v in by_web.items()},
        "row_nll_sums": nll_sums.tolist(),
        "row_byte_sums": byte_sums.tolist(),
    }


def run_benchmark_v3(args, net: GolfoTitanLM, opt: TitanOptim, device: str):
    from .fused_loss_v3 import fused_ce_calib

    print(f"=== FASE 0 v3 · BENCHMARK GB10 ({args.preset}, micro={args.micro}, batch={args.batch}, ademamix={opt.use_ademamix}) ===", flush=True)
    net.train()
    obj_fn = net.objective if args.no_compile else torch.compile(net.objective, dynamic=False)
    z_scale_t = torch.ones((), device=device, dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats()
    step_times, fb_times, op_times = [], [], []
    accum = args.batch // args.micro
    n_bench = args.bench_steps
    for s in range(n_bench):
        t0 = time.monotonic()
        net.zero_grad(set_to_none=True)
        net.reset_load_accum()
        for _ in range(accum):
            x_in = torch.randint(2, 16384, (args.micro, SEQ_LEN), device=device)
            y_tg = torch.randint(2, 16384, (args.micro, SEQ_LEN), device=device)
            with torch.autocast("cuda", torch.bfloat16):
                loss, _ = obj_fn(x_in, y_tg, ce_fn=fused_ce_calib, z_loss_scale=z_scale_t)
                scaled = loss * (args.micro / args.batch)
            scaled.backward()
        torch.cuda.synchronize()
        t1 = time.monotonic()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(s, 1000)
        net.update_router_biases(0.005)
        torch.cuda.synchronize()
        t2 = time.monotonic()
        dt = t2 - t0
        step_times.append(dt)
        fb_times.append(t1 - t0)
        op_times.append(t2 - t1)
        if s < 3 or (s + 1) % 5 == 0:
            print(
                f"  bench step {s+1:2d}/{n_bench}: fwd+bwd={t1-t0:.3f}s opt={t2-t1:.3f}s tot={dt:.3f}s ({args.batch*SEQ_LEN/dt:,.0f} tok/s)",
                flush=True,
            )

    tail = slice(3, None) if len(step_times) > 5 else slice(None)
    med_dt = sorted(step_times[tail])[len(step_times[tail]) // 2]
    med_fb = sorted(fb_times[tail])[len(fb_times[tail]) // 2]
    med_op = sorted(op_times[tail])[len(op_times[tail]) // 2]
    med_tps = args.batch * SEQ_LEN / med_dt
    alloc = torch.cuda.max_memory_allocated() / (1 << 30)
    resv = torch.cuda.max_memory_reserved() / (1 << 30)
    print(
        f"RESULTADO BENCHMARK v3 ({args.preset}, micro={args.micro}, B={args.batch}): "
        f"fwd+bwd={med_fb:.3f}s opt={med_op:.3f}s -> mediana={med_tps:,.0f} tok/s | "
        f"VRAM alloc={alloc:.2f} GiB resv={resv:.2f} GiB | "
        f"100M≈{100e6/med_tps/3600:.2f}h | 500M≈{500e6/med_tps/3600:.2f}h | 1920M≈{1920e6/med_tps/3600:.2f}h",
        flush=True,
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=sorted(TITAN_PRESETS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    # Overrides arquitectónicos para ablaciones de una sola variable
    ap.add_argument("--shared-emb-cols", type=int, default=None)
    ap.add_argument("--embed-dim", type=int, default=None)
    ap.add_argument("--mos-rank", type=int, default=None)
    ap.add_argument("--cache-heads", type=int, default=None)
    ap.add_argument("--lex-half-dim", type=int, default=None)
    ap.add_argument("--post-engram-dim", type=int, default=None)
    ap.add_argument("--no-post-engram", action="store_true")
    ap.add_argument("--no-char-ngrams", action="store_true")
    ap.add_argument("--all-global-attn", action="store_true")
    # Optimizador y calendario
    ap.add_argument("--no-ademamix", action="store_true")
    ap.add_argument("--ademamix-all", action="store_true", help="Aplica AdEMAMix también a tablas dispersas (por defecto: solo densos + AdamW tablas)")
    ap.add_argument("--ademamix-alpha", type=float, default=4.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.999)
    ap.add_argument("--ademamix-auto-beta3", action="store_true", help="Escala beta3 en pilotos cortos (1 - 15/steps)")
    ap.add_argument("--no-polar-express", action="store_true")
    ap.add_argument("--no-wrouter", action="store_true", help="Desactiva balanceo MoE ponderado por idioma (wRouter)")
    ap.add_argument("--canon-kernel", type=int, default=None)
    ap.add_argument("--lr-muon", type=float, default=None)
    ap.add_argument("--lr-floor", type=float, default=None)
    ap.add_argument("--decay-frac", type=float, default=None)
    ap.add_argument("--ema-rate", type=float, default=None)
    ap.add_argument("--swa-last-frac", type=float, default=0.10)
    ap.add_argument("--swa-every", type=int, default=20)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--dev-proxy", type=str, default="")
    ap.add_argument("--resume-every-steps", type=int, default=250)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-triton-ce", action="store_true")
    ap.add_argument("--skip-live-audit", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--benchmark-only", action="store_true")
    ap.add_argument("--bench-steps", type=int, default=10)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    overrides: dict[str, object] = {}
    if args.shared_emb_cols is not None:
        overrides["shared_emb_cols"] = args.shared_emb_cols
    if args.embed_dim is not None:
        overrides["embed_dim"] = args.embed_dim
    if args.mos_rank is not None:
        overrides["mos_rank"] = args.mos_rank
    if args.cache_heads is not None:
        overrides["cache_heads"] = args.cache_heads
    if args.lex_half_dim is not None:
        overrides["lex_half_dim"] = args.lex_half_dim
    if args.post_engram_dim is not None:
        overrides["post_engram_dim"] = args.post_engram_dim
    if args.canon_kernel is not None:
        overrides["canon_kernel"] = args.canon_kernel
    if args.no_post_engram:
        overrides["use_post_engram"] = False
    if args.no_char_ngrams:
        overrides["use_char_ngrams"] = False
    if args.all_global_attn:
        p0 = TITAN_PRESETS[args.preset]
        overrides["layer_windows"] = tuple(0 for _ in range(int(p0.model_kwargs["num_hidden_layers"])))

    preset, net = build_titan_preset(args.preset, **overrides)
    vmaps = build_vocab_maps_v3(max_ngrams=net.config.max_char_ngrams, char_buckets=net.config.char_buckets)
    net.set_vocab_maps(vmaps)

    batch = args.batch or preset.batch
    micro = args.micro or preset.default_micro
    max_rows = args.max_rows or preset.max_rows
    if batch % micro != 0:
        raise ValueError(f"--batch ({batch}) debe ser divisible por --micro ({micro})")
    if max_rows % batch != 0:
        raise ValueError(f"--max-rows ({max_rows}) debe ser divisible por --batch ({batch})")

    steps = max_rows // batch
    lr_muon = args.lr_muon if args.lr_muon is not None else preset.lr_muon
    lr_floor = args.lr_floor if args.lr_floor is not None else preset.lr_floor
    decay_frac = args.decay_frac if args.decay_frac is not None else preset.decay_frac
    ema_rate = args.ema_rate if args.ema_rate is not None else preset.ema_rate
    use_ademamix = not args.no_ademamix
    ademamix_dense_only = not args.ademamix_all
    use_polar_express = not args.no_polar_express
    use_wrouter = not args.no_wrouter

    def make_opt(m: GolfoTitanLM) -> TitanOptim:
        return TitanOptim(
            m,
            batch=batch,
            total_steps=steps,
            lr_muon=lr_muon,
            lr_tokens=preset.lr_tokens,
            lr_lex=preset.lr_lex,
            lr_head=preset.lr_head,
            use_polar_express=use_polar_express,
            use_ademamix=use_ademamix,
            ademamix_dense_only=ademamix_dense_only,
            ademamix_alpha=args.ademamix_alpha,
            ademamix_beta3=args.ademamix_beta3,
            ademamix_auto_beta3=args.ademamix_auto_beta3,
            warmup=max(1, round(8 * (128.0 / batch))),
            ramp=max(1, round(500 * (128.0 / batch))),
            decay_frac=decay_frac,
            floor=lr_floor,
        )

    if args.plan_only:
        opt = make_opt(net)
        rep = static_budget_v3(net, opt, max_rows, batch)
        live = None if args.skip_live_audit else audit_flops_live_v3(net, opt, max_rows, batch)
        print(json.dumps({
            "preset": preset.name,
            "desc": preset.description,
            "use_ademamix": use_ademamix,
            "ademamix_beta3_eff": opt.ademamix_beta3_eff,
            "budget": rep,
            "live_audit": live,
            "n_param_groups_audited": len(opt.param_audit),
        }, indent=2, ensure_ascii=False))
        return

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Se requiere GPU CUDA con BF16.")
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_FILE.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        net = net.to(device).train()
        opt = make_opt(net)
        rep = static_budget_v3(net, opt, max_rows, batch)
        live = None if args.skip_live_audit else audit_flops_live_v3(net, opt, max_rows, batch)
        is_full_run = max_rows == preset.max_rows
        if is_full_run and not rep["pasa_verificar_buffers"]:
            raise ValueError(f"Buffers persistentes >= 0,1 % del modelo: {rep['ratio_buffers_persistentes']}")
        if rep["flops_max_convencion_lider"] > MINIGOLFO_CAP:
            raise ValueError(f"Excede 3e17 FLOPs: {rep}")
        if live is not None and not live["within_300pf"]:
            raise ValueError(f"Auditoría FlopCounterMode en vivo excede 3e17: {live}")
        if live is not None and not live["within_295pf"] and is_full_run:
            raise ValueError(f"Corrida completa supera margen de seguridad 295 PF: {live}")

        if args.benchmark_only:
            args.batch = batch
            args.micro = micro
            run_benchmark_v3(args, net, opt, device)
            return

        from .fused_loss_v3 import fused_ce_calib
        ce_fn = None if args.no_triton_ce else fused_ce_calib

        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        cache_dir = CACHE_DIR_DEFAULT
        dev_range = tuple(int(x) for x in args.dev_proxy.split(":")) if args.dev_proxy else None
        if dev_range is not None and dev_range[0] < max_rows:
            raise ValueError(f"El proxy dev {dev_range} se solapa con max_rows={max_rows}")
        corpus_rows = max(max_rows, dev_range[1] if dev_range else 0)
        corpus = ContiguousCorpus(corpus_rows, cache_dir)

        rw_mid = compute_global_row_weights_v3(
            corpus.lids[:max_rows], corpus.wiki[:max_rows],
            preset.lang_alpha_mid, preset.byte_lang_beta_mid, preset.wiki_boost_mid,
        )
        rw_cool = compute_global_row_weights_v3(
            corpus.lids[:max_rows], corpus.wiki[:max_rows],
            preset.lang_alpha_cool, preset.byte_lang_beta_cool, preset.wiki_boost_cool,
        )
        wrouter_all = compute_wrouter_weights_v3(corpus.lids[:max_rows]) if use_wrouter else None

        recipe = {
            "preset": preset.name,
            "seed": args.seed,
            "batch": batch,
            "micro": micro,
            "max_rows": max_rows,
            "filas_repetidas": 0,
            "steps": steps,
            "overrides": overrides,
            "use_ademamix": use_ademamix,
            "ademamix_dense_only": ademamix_dense_only,
            "ademamix_alpha": args.ademamix_alpha,
            "ademamix_beta3_eff": opt.ademamix_beta3_eff,
            "use_polar_express": use_polar_express,
            "use_wrouter": use_wrouter,
            "lr_muon": lr_muon,
            "lr_floor": lr_floor,
            "decay_frac": decay_frac,
            "ema_rate": ema_rate,
            "swa_last_frac": args.swa_last_frac,
            "lang_r_corpus": LANG_R_CORPUS,
            "dataset": DATASET,
            "revision": REVISION,
            "tokenizer_sha256": OFFICIAL_TOKENIZER_SHA256,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "budget": rep,
            "live_audit": live,
            "config": net.config.to_dict(),
            "codigo": {
                f: sha256_file(HERE / f)
                for f in ("vocab_v3.py", "fused_loss_v3.py", "corpus_v3.py", "modeling_v3.py", "optim_v3.py", "presets_v3.py", "train_v3.py")
            },
        }
        recipe_p = out / "receta.json"
        if (out / "resumen.json").exists():
            raise FileExistsError(f"Ejecución ya finalizada en {out}")
        recipe_norm = json.loads(json.dumps(recipe, ensure_ascii=False))
        if recipe_p.exists() and json.loads(recipe_p.read_text()) != recipe_norm:
            raise ValueError(f"La receta cambió en {out}; usa otra carpeta.")
        recipe_p.write_text(json.dumps(recipe, indent=2, ensure_ascii=False) + "\n")

        resume_p = out / "resume.pt"
        if resume_p.is_file():
            ema, swa, state = load_resume_v3(resume_p, net, opt, device)
            if swa is None and args.swa_last_frac > 0:
                swa = {k: torch.zeros_like(v) for k, v in net.state_dict().items()}
            print(f"REANUDADO {out} desde paso {state['paso']}/{steps}", flush=True)
        else:
            ema = {k: v.clone() for k, v in net.state_dict().items()}
            swa = ({k: torch.zeros_like(v) for k, v in net.state_dict().items()} if args.swa_last_frac > 0 else None)
            state = {"paso": 0, "segundos": 0.0, "huellas": {}, "vram": 0.0, "swa_n": 0}

        obj_fn = net.objective if args.no_compile else torch.compile(net.objective, dynamic=False)
        start_step = int(state["paso"])
        elapsed_prev = float(state["segundos"])
        swa_n = int(state.get("swa_n", 0))
        swa_start = int(steps * (1.0 - args.swa_last_frac)) if args.swa_last_frac > 0 else steps + 1

        cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
        cuts = {max(1, steps * p // 100): p for p in cut_pcts}

        sd_now = net.state_dict()
        fp_keys = [k for k, v in sd_now.items() if v.is_floating_point()]
        params_fp = [sd_now[k] for k in fp_keys]
        ema_fp = [ema[k] for k in fp_keys]
        swa_fp = [swa[k] for k in fp_keys] if swa is not None else None
        non_fp_keys = [k for k, v in sd_now.items() if not v.is_floating_point()]

        t0 = time.monotonic()
        last_step, last_time = start_step, elapsed_prev
        lang_sum = torch.zeros(4, device=device, dtype=torch.float64)
        lang_cnt = torch.zeros(4, device=device, dtype=torch.int64)
        z_scale_t = torch.ones((), device=device, dtype=torch.float32)

        log_p = out / "log.jsonl"
        with log_p.open("a" if start_step > 0 else "w", buffering=1) as stream:
            for i in range(start_step, steps):
                step = i + 1
                s0, s1 = i * batch, step * batch
                tok_np = corpus.slice_rows(s0, s1)
                frac_step = step / max(1.0, float(steps))
                if frac_step <= 0.60:
                    p1 = frac_step / 0.60
                    rw_np = ((1.0 - p1) + p1 * rw_mid[s0:s1]).astype(np.float32)
                else:
                    p2 = min(1.0, (frac_step - 0.60) / 0.40)
                    rw_np = ((1.0 - p2) * rw_mid[s0:s1] + p2 * rw_cool[s0:s1]).astype(np.float32)
                z_scale_t.fill_(1.0 - 0.5 * max(0.0, (frac_step - 0.60) / 0.40))
                lid_step = torch.from_numpy(corpus.lids[s0:s1]).to(device, dtype=torch.long, non_blocking=True)

                net.zero_grad(set_to_none=True)
                net.reset_load_accum()
                loss_acc = torch.zeros((), device=device)
                unw_acc = torch.zeros((), device=device)

                for m0 in range(0, batch, micro):
                    m1 = m0 + micro
                    b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                    b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                    b_wr = (
                        torch.from_numpy(wrouter_all[s0 + m0 : s0 + m1]).to(device, dtype=torch.float32, non_blocking=True)
                        if wrouter_all is not None
                        else None
                    )
                    with torch.autocast("cuda", torch.bfloat16):
                        part, tok_nll = obj_fn(
                            b_tok[:, :-1], b_tok[:, 1:],
                            row_weights=b_rw, router_tok_weights=b_wr, ce_fn=ce_fn, z_loss_scale=z_scale_t,
                        )
                        scaled = part * (micro / batch)
                    scaled.backward()
                    loss_acc += scaled.detach()
                    row_nll = tok_nll.mean(dim=-1).to(torch.float64)
                    unw_acc += row_nll.mean().to(torch.float32) * (micro / batch)
                    b_lid = lid_step[m0:m1]
                    lang_sum.scatter_add_(0, b_lid, row_nll)
                    lang_cnt.scatter_add_(0, b_lid, torch.ones_like(b_lid, dtype=torch.int64))

                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                lr = opt.step(i, steps)

                frac_i = i / max(1, steps - 1)
                if frac_i < 0.85:
                    gamma_r = 0.005
                elif frac_i < 0.90:
                    gamma_r = 0.005 * (0.90 - frac_i) / 0.05
                else:
                    gamma_r = 0.0
                net.update_router_biases(gamma_r)

                alpha = max(1.0 / step, ema_rate)
                torch._foreach_lerp_(ema_fp, params_fp, alpha)

                if swa_fp is not None and step >= swa_start and ((step - swa_start) % max(1, args.swa_every) == 0 or step == steps):
                    swa_n += 1
                    torch._foreach_lerp_(swa_fp, params_fp, 1.0 / float(swa_n))
                    for k in non_fp_keys:
                        swa[k].copy_(sd_now[k])

                do_cut = step in cuts and (is_full_run or cuts[step] == 100)
                do_save = (step % args.resume_every_steps == 0) or do_cut or (step == steps)

                if step <= 3 or step % 25 == 0 or do_save:
                    torch.cuda.synchronize()
                    state["vram"] = max(state["vram"], torch.cuda.max_memory_allocated() / (1 << 30))
                    elapsed = elapsed_prev + (time.monotonic() - t0)
                    tps = round((step - last_step) * batch * SEQ_LEN / max(1e-6, elapsed - last_time))
                    ls_cpu = lang_sum.cpu().tolist()
                    lc_cpu = lang_cnt.cpu().tolist()
                    rec = {
                        "paso": step,
                        "tokens": step * batch * SEQ_LEN,
                        "perdida": round(float(loss_acc), 5),
                        "sin_ponderar": round(float(unw_acc), 5),
                        "por_lengua": {l: round(ls_cpu[k] / max(1, lc_cpu[k]), 5) for k, l in enumerate(LANGS)},
                        "grad": round(float(grad), 4),
                        "lr": round(lr, 7),
                        "segundos": round(elapsed, 2),
                        "vram_gib": round(state["vram"], 2),
                        "tokens_por_s": tps,
                    }
                    lang_sum.zero_()
                    lang_cnt.zero_()
                    last_step, last_time = step, elapsed
                    line = json.dumps(rec, allow_nan=False)
                    print(line, file=stream)
                    print(line, flush=True)

                if do_cut and is_full_run:
                    ck_name = f"ck_{cuts[step]:03d}"
                    for k in non_fp_keys:
                        ema[k].copy_(sd_now[k])
                    export_hf_v3(net, ema, out / ck_name)
                    state["huellas"][ck_name] = sha256_file(out / ck_name / "model.safetensors")
                    if cuts[step] == 100 and swa is not None and swa_n > 0:
                        export_hf_v3(net, swa, out / "ck_100_swa")
                        state["huellas"]["ck_100_swa"] = sha256_file(out / "ck_100_swa/model.safetensors")

                if do_save:
                    state["paso"] = step
                    state["segundos"] = elapsed_prev + (time.monotonic() - t0)
                    state["swa_n"] = swa_n
                    save_resume_v3(resume_p, net, opt, ema, swa, state)

        proxy_res = None
        proxy_swa = None
        if dev_range is not None:
            for k in non_fp_keys:
                ema[k].copy_(sd_now[k])
            shared_eval_fn = (
                torch.compile(net.objective, dynamic=False)
                if (not args.no_compile and device.startswith("cuda"))
                else net.objective
            )
            proxy_res = eval_dev_proxy_v3(
                net, ema, corpus, vmaps["byte_lengths"], dev_range[0], dev_range[1], device,
                ce_fn=ce_fn, compile_eval=(not args.no_compile), eval_fn=shared_eval_fn,
            )
            (out / "proxy_dev.json").write_text(json.dumps(proxy_res, indent=2) + "\n")
            print(
                f"PROXY DEV EMA {out.name}: all={proxy_res['weighted_all']} | wiki={proxy_res['weighted_wiki']} | "
                f"web={proxy_res['weighted_web']} | 80w={proxy_res['weighted_proxy_80w']} | by_lang={proxy_res['by_lang']}",
                flush=True,
            )
            if swa is not None and swa_n > 0:
                proxy_swa = eval_dev_proxy_v3(
                    net, swa, corpus, vmaps["byte_lengths"], dev_range[0], dev_range[1], device,
                    ce_fn=ce_fn, compile_eval=(not args.no_compile), eval_fn=shared_eval_fn,
                )
                (out / "proxy_dev_swa.json").write_text(json.dumps(proxy_swa, indent=2) + "\n")
                print(
                    f"PROXY DEV SWA {out.name} (n={swa_n}): all={proxy_swa['weighted_all']} | 80w={proxy_swa['weighted_proxy_80w']} | by_lang={proxy_swa['by_lang']}",
                    flush=True,
                )

        elapsed_total = state["segundos"]
        summary = {
            **recipe,
            "etapa": "minigolfo",
            "parcial": not is_full_run,
            "tokens": max_rows * SEQ_LEN,
            "semilla": args.seed,
            "parametros": rep["parametros_totales"],
            "parametros_activos": rep["parametros_activos_fila"],
            "flops_6nd": rep["flops_6nd_fila"],
            "sha256_safetensors": state["huellas"],
            "segundos": round(elapsed_total, 2),
            "horas_gpu": round(elapsed_total / 3600.0, 4),
            "tokens_por_s": round(max_rows * SEQ_LEN / max(1e-6, elapsed_total)),
            "vram_max_gb": round(state["vram"], 3),
            "gpus": 1,
            "proxy_summary": {k: v for k, v in proxy_res.items() if not k.startswith("row_")} if proxy_res else None,
            "proxy_swa_summary": {k: v for k, v in proxy_swa.items() if not k.startswith("row_")} if proxy_swa else None,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"COMPLETADO {out} · {max_rows*SEQ_LEN:,} tokens en {elapsed_total/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
