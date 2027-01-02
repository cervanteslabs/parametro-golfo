"""Package Picaro V6 joint-memory checkpoints (ck_010..ck_100) with cut-matched tables, optional
0.8/0.2 ck_100+ck_075 interpolation (crediting PR #254/#274), and 12-state RFC 3629 UTF-8 DFA.

Every cut receives strictly causal tables built ONLY from rows already seen by that cut:
  ck_010 (75,840 rows)  -> S1 ([0, 62,400))
  ck_025 (189,600 rows) -> S3 ([0, 187,200))
  ck_050 (379,200 rows) -> S6 ([0, 374,400))
  ck_075 (568,800 rows) -> R  ([0, 500,000))
  ck_100 (758,400 rows) -> R  ([0, 500,000))
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SCRIPT_DIR = Path(__file__).resolve().parent
FRONTIER_DIR = SCRIPT_DIR.parent / "frontier"
for p in (SCRIPT_DIR, FRONTIER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CUT_TABLE_MAP = {
    "ck_010": "S1",
    "ck_025": "S3",
    "ck_050": "S6",
    "ck_075": "R",
    "ck_100": "R",
}


def package_cut(
    ck_dir: Path,
    tables_dir: Path,
    out_dir: Path,
    table_name: str,
    interp_ck075_dir: Path | None = None,
    interp_alpha: float = 0.0,
    use_dfa: bool = True,
) -> dict:
    from utf8_dfa import build_utf8_dfa_tables

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ck_dir.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copyfile(f, out_dir / f.name)

    sd = load_file(str(ck_dir / "model.safetensors"))
    if interp_ck075_dir is not None and interp_alpha > 0.0:
        sd075 = load_file(str(interp_ck075_dir / "model.safetensors"))
        a = float(interp_alpha)
        for k, v in sd.items():
            if v.is_floating_point() and not k.endswith("router_bias") and k in sd075:
                sd[k] = ((1.0 - a) * v.float() + a * sd075[k].float()).to(v.dtype)
        print(f"[package] Applied {(1-a):.2f}*ck_100 + {a:.2f}*ck_075 interpolation", flush=True)

    tabs = torch.load(tables_dir / f"{table_name}.pt", map_location="cpu", weights_only=True)
    info = json.loads((tables_dir / f"{table_name}.json").read_text(encoding="utf-8"))
    for k, v in tabs.items():
        sd[k] = v.contiguous()

    cfg = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
    cfg["ngram_sizes"] = info["sizes"]
    cfg["use_utf8_dfa"] = bool(use_dfa)
    if use_dfa:
        dfa_info = build_utf8_dfa_tables(out_dir / "tokenizer.json")
        cfg["dfa_num_states"] = int(dfa_info["next_state"].shape[0])
        cfg["dfa_unknown_idx"] = int(dfa_info["unknown_idx"])
        sd["dfa_next"] = torch.from_numpy(dfa_info["next_state"]).to(torch.int16)
        sd["dfa_allowed"] = torch.from_numpy(dfa_info["allowed"]).to(torch.bool)

    cfg["auto_map"] = {
        "AutoConfig": "modeling_picaro_v6.PicaroV6JointConfig",
        "AutoModelForCausalLM": "modeling_picaro_v6.PicaroV6JointForCausalLM",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    total_elems = sum(int(v.numel()) for v in sd.values())
    (out_dir / "memoria.json").write_text(
        json.dumps(
            {
                "tabla": table_name,
                "interp_ck075_alpha": float(interp_alpha) if interp_ck075_dir is not None else 0.0,
                "use_utf8_dfa": bool(use_dfa),
                "total_safetensors_elements": total_elems,
                **info,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[package] {out_dir.name} <- {table_name} (elements={total_elems:,}, dfa={use_dfa})", flush=True)
    return {"table": table_name, "total_elements": total_elems}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuts", default="ck_010,ck_025,ck_050,ck_075,ck_100")
    ap.add_argument("--interp-alpha", type=float, default=0.0, help="Alpha for (1-a)*ck_100 + a*ck_075")
    ap.add_argument("--no-dfa", action="store_true")
    args = ap.parse_args()

    for c in [x.strip() for x in args.cuts.split(",") if x.strip()]:
        interp_dir = (args.run / "ck_075") if (c == "ck_100" and args.interp_alpha > 0.0) else None
        package_cut(
            ck_dir=args.run / c,
            tables_dir=args.tables,
            out_dir=args.out / c,
            table_name=CUT_TABLE_MAP[c],
            interp_ck075_dir=interp_dir,
            interp_alpha=args.interp_alpha if c == "ck_100" else 0.0,
            use_dfa=not args.no_dfa,
        )


if __name__ == "__main__":
    main()
