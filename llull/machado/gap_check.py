"""Brecha de memorización (solo lectura, solo CPU).

Para un checkpoint HF, compara la NLL media (nats/token) en:
  - filas VISTAS: muestra de las primeras U filas únicas del entrenamiento;
  - filas RESERVADAS: muestra de filas >= 1.900.000 (shard 3, cola), que ningún run usa.
Brecha = NLL_reservadas − NLL_vistas. Si crece entre cortes, el modelo memoriza.
También resume log.jsonl: NLL de entrenamiento al final de cada época (U filas / batch pasos).

Uso: python -I gap_check.py RUN_DIR [--unique-rows 100000] [--n 48] [--threads 12] [--cuts ck_100]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

CACHE = "/workspace/cache"
ROW = 1001
RPS = 500_000
LANGS = {0: "es", 1: "ca", 2: "gl", 3: "eu"}


def load_rows(idx):
    toks, langs = [], []
    for r in idx:
        s, o = divmod(int(r), RPS)
        mm = np.memmap(f"{CACHE}/shard_{s}_tokens.uint16", dtype=np.uint16, mode="r", shape=(RPS, ROW))
        lm = np.memmap(f"{CACHE}/shard_{s}_lang.int8", dtype=np.int8, mode="r", shape=(RPS,))
        toks.append(np.asarray(mm[o], dtype=np.int64))
        langs.append(int(lm[o]))
    return torch.from_numpy(np.stack(toks)), langs


@torch.no_grad()
def nll(model, toks, bs=4):
    out = []
    for i in range(0, len(toks), bs):
        b = toks[i : i + bs]
        logits = model(input_ids=b[:, :-1]).logits.float()
        lp = torch.log_softmax(logits, -1).gather(-1, b[:, 1:, None]).squeeze(-1)
        out.extend((-lp.mean(1)).tolist())
    return out


def per_lang(vals, langs):
    d = {}
    for v, l in zip(vals, langs):
        d.setdefault(LANGS.get(l, str(l)), []).append(v)
    return {k: round(float(np.mean(v)), 4) for k, v in sorted(d.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--unique-rows", type=int, default=100_000)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--cuts", type=str, default="ck_100")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM

    rng = np.random.default_rng(0)
    seen_idx = np.sort(rng.choice(a.unique_rows, a.n, replace=False))
    res_idx = np.sort(rng.choice(np.arange(1_900_000, 2_000_000), a.n, replace=False))
    seen, seen_l = load_rows(seen_idx)
    res, res_l = load_rows(res_idx)

    report = {"run": str(a.run), "unique_rows": a.unique_rows, "n": a.n, "cuts": {}}
    log = a.run / "log.jsonl"
    if log.exists():
        steps_per_epoch = a.unique_rows / a.batch
        recs = [json.loads(x) for x in log.read_text().splitlines() if x.startswith("{")]
        ep = {}
        for r in recs:
            e = int(r["step"] // steps_per_epoch)
            ep[e] = round(r["unw_nll"], 4)
        report["train_nll_end_of_epoch"] = ep

    for ck in a.cuts.split(","):
        d = a.run / ck
        model = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, torch_dtype=torch.float32).eval()
        vs, vr = nll(model, seen), nll(model, res)
        report["cuts"][ck] = {
            "nll_seen": round(float(np.mean(vs)), 4),
            "nll_reserved": round(float(np.mean(vr)), 4),
            "gap": round(float(np.mean(vr) - np.mean(vs)), 4),
            "seen_by_lang": per_lang(vs, seen_l),
            "reserved_by_lang": per_lang(vr, res_l),
        }
        sl, rl = report["cuts"][ck]["seen_by_lang"], report["cuts"][ck]["reserved_by_lang"]
        report["cuts"][ck]["gap_by_lang"] = {k: round(rl[k] - sl[k], 4) for k in sl if k in rl}
        print(json.dumps({ck: report["cuts"][ck]}), flush=True)
        del model
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
