"""One chronological pass over the next repeated rows. No exam data is read here."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from audit import charges, gains, schedule
from bpe_pairs import penalize
from packaging_v9 import export, interpolate, load_v8, stage
from tables import TableCache, read_shard

SHARD_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
RECIPE = dict(batch=2, lr=.004, weight_decay=.01, clip=.1, ema_update=.02, seed=101)


def token_sizes(tokenizer: Path) -> np.ndarray:
    # Each ByteLevel symbol encodes one byte. Special tokens have no text bytes.
    vocab = json.loads(tokenizer.read_text())["model"]["vocab"]
    sizes = np.zeros(len(vocab), dtype=np.int32)
    for symbol, i in vocab.items():
        if i > 1:
            sizes[i] = len(symbol)
    return sizes


def nll(lp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return -lp.gather(2, y.unsqueeze(-1)).squeeze(-1).sum(1)


@torch.no_grad()
def panel(model, baseline, ema, x, y, cached, lookup) -> torch.Tensor:
    # Six nested variants. BPE always comes last within each route.
    ng, full = model.stack(x, cached, lookup, ema)
    mixed = model.blend(x, lookup, ema, full)
    outputs = (baseline.frozen(x)[0], cached[0], penalize(cached[0], x, model.bpe_pairs),
               penalize(ng, x, model.bpe_pairs), full, mixed)
    return torch.stack([nll(lp, y) for lp in outputs], -1).double() / math.log(2)


def calibrate(model, baseline, data: torch.Tensor, langs: np.ndarray, sizes: np.ndarray) -> dict:
    gates = model.gates
    ema = copy.deepcopy(gates).requires_grad_(False)
    opt = torch.optim.AdamW(gates.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    device = model.embed_tokens.weight.device
    weights = torch.tensor([.4 / .7 if lang == "es" else 2. for lang in langs], device=device)
    scores = []
    grad_peak = {name: 0. for name in gates}
    half = len(data) // 2
    for start in range(0, len(data), RECIPE["batch"]):
        batch = data[start:start + RECIPE["batch"]].long().to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        # Cache only the current two rows. A full dense FP32 log-p cache would be 125 GiB.
        cached = model.frozen(x)
        lookup = model.retrieve(x)
        if start >= half:
            scores.append(panel(model, baseline, ema, x, y, cached, lookup).cpu())
        opt.zero_grad(set_to_none=True)
        ng, full = model.stack(x, cached, lookup, gates, fit=True)
        row_weight = weights[start:start + len(x)]
        # Separate objectives on the same chronological batch. The phrase gate sees
        # the detached pre-update n-gram distribution, never a fit to these targets.
        loss = nll(penalize(ng, x, model.bpe_pairs), y) + nll(full, y)
        ((loss * row_weight).mean() / y.size(1)).backward()
        for name, gate in gates.items():
            norm = torch.nn.utils.clip_grad_norm_(gate.parameters(), RECIPE["clip"], error_if_nonfinite=True)
            grad_peak[name] = max(grad_peak[name], norm.item())
        opt.step()
        with torch.no_grad():
            for avg, live in zip(ema.parameters(), gates.parameters()):
                avg.lerp_(live, RECIPE["ema_update"])
        if start % 128 == 0:
            print(f"calibrated {start + len(x)}/{len(data)}", flush=True)
    gates.load_state_dict(ema.state_dict())
    byte_count = sizes[data[half:, 1:].numpy()].sum(-1)
    result = gains(torch.cat(scores).numpy(), byte_count, langs[half:], model.config.posthoc_rutas_mode)
    return dict(prequential=result, peak_grad_norm=grad_peak, panel_rows=half,
                panel_bytes=int(byte_count.sum()), bootstrap_replicates=2000)


def load_joint_gate(model, cut: Path, earlier: Path | None = None, weight: float = 0.0, freeze: bool = False) -> dict:
    """[memoria conjunta] gates["ng"] from the gate trained with the network (ng_joint.safetensors of the cut), for
    ck_100 interpolated with ck_075 exactly like the network ((1 - w) * ck_100 + w * ck_075)."""
    from safetensors.torch import load_file
    loaded = []
    # [memoria de frases conjunta] phrase_joint.safetensors (gates["phrase"]) when the run also trained that gate
    for name, fname in (("ng", "ng_joint.safetensors"), ("phrase", "phrase_joint.safetensors")):
        if name == "phrase" and not (cut / fname).exists():
            continue
        sd = load_file(str(cut / fname))
        if earlier is not None and weight:
            old = load_file(str(earlier / fname))
            sd = {k: (1 - weight) * v + weight * old[k] for k, v in sd.items()}
        gate = model.gates[name]
        gate.load_state_dict({k: v.to(next(gate.parameters()).device) for k, v in sd.items()})
        gate.requires_grad_(not freeze)
        loaded.append(name)
    return {"origen": cut.name, "interp_ck075": weight if earlier is not None else 0.0, "congelada": freeze,
            "compuertas": loaded}


def run(args: argparse.Namespace, rows: torch.Tensor, langs: np.ndarray, n: int = 2048,
        tranche: int = 62400, bits: int = 25) -> dict:
    torch.manual_seed(RECIPE["seed"])
    if torch.device(args.device).type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    src, out = args.source, args.output
    summary = json.loads((src / "resumen.json").read_text())
    cfg = json.loads((src / "config.json").read_text())
    ledger = schedule(summary, cfg, len(rows), n, tranche)
    a, b = ledger["calibration"]
    tokenizer = src / "ck_100" / "tokenizer.json"
    cache = TableCache(args.cache, rows, tokenizer, args.device, bits)
    dst = out / "ck_100"
    if out.resolve() == src.resolve() or (out / "posthoc_audit.json").exists():
        raise ValueError("use a new output directory")
    stage(src / "ck_100", dst)
    model = load_v8(src / "ck_100", dst, args.device)
    if args.rutas != "none":
        for moe in model.moe_layers():
            if moe.dynamic_k or not (2 <= moe.top_k <= moe.n_experts - 2):
                raise ValueError("rutas6 requires fixed k, 2 <= k <= experts-2")
    total = interpolate(model, src / "ck_075", args.interp_ck075_weight)
    model.requires_grad_(False)
    model.init_gates()
    if args.ng_joint:  # [memoria conjunta] warm start (or freeze) the n-gram gate trained with the network
        joint = load_joint_gate(model, src / "ck_100", src / "ck_075", args.interp_ck075_weight, args.ng_joint_freeze)
    gate_params = sum(p.numel() for p in model.gates.parameters())
    ledger.update(charges(summary, model.config, ledger, total, gate_params, args.rutas, rows.size(1)))
    if args.ng_joint:
        ledger["memoria_conjunta"] = joint
    ledger.update(recipe=RECIPE, gate_params=gate_params, interp_ck075_weight=args.interp_ck075_weight,
                  rutas=args.rutas, tokens=(ledger["rows_trained"] + n) * (rows.size(1) - 1),
                  panel_range=[a + n // 2, b], cuts={}, source=src.name)
    print(json.dumps(ledger, indent=2), flush=True)
    tables, ledger["fitting"] = cache.get(len(rows), tuple(ledger["exclude_range"]))
    model.install(tables, rows.size(1), args.rutas, args.table_device)
    del tables
    baseline = load_v8(src / "ck_100", dst, args.device)
    ledger.update(calibrate(model, baseline, rows[a:b], langs[a:b], token_sizes(tokenizer)))
    del baseline
    # Inference checks use synthetic ids only. No extra reads of training rows or exam prompts.
    probe = torch.randint(2, 128, (1, 64), device=args.device)
    for cut in (["ck_100"] if args.final_only else ["ck_100", "ck_075", "ck_050", "ck_025", "ck_010"]):
        dest = out / cut
        if cut != "ck_100":
            stage(src / cut, dest)
            model = load_v8(src / cut, dest, args.device)
            model.init_gates()  # fixed priors only, no future calibration in earlier cuts
            if args.ng_joint:  # [memoria conjunta] the n-gram gate this cut trained with its network
                load_joint_gate(model, src / cut)
        tables, info = cache.get(ledger["prefix_at_cut"][cut])
        model.install(tables, rows.size(1), args.rutas if cut == "ck_100" else "none", args.table_device)
        model.eval()
        info.update(export(model, dest, probe))
        ledger["cuts"][cut] = info
        print(cut, info, flush=True)
        del model, tables
    (out / "posthoc_audit.json").write_text(json.dumps(ledger, indent=2, allow_nan=False) + "\n")
    return ledger


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "cache", "shard"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--table-device", choices=("auto", "cpu", "device"), default="auto")
    parser.add_argument("--interp-ck075-weight", type=float, default=.2)
    parser.add_argument("--rutas", choices=("none", "rutas3", "rutas6"), default="rutas6")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--ng-joint", action="store_true", help="[memoria conjunta] gates[ng] from ng_joint.safetensors")
    parser.add_argument("--ng-joint-freeze", action="store_true", help="[memoria conjunta] keep it fixed in calibration")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    for path, digest in ((args.shard, SHARD_SHA), (args.source / "ck_100" / "tokenizer.json", TOKENIZER_SHA)):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"unrecognized official file {path}")
    run(args, *read_shard(args.shard))
