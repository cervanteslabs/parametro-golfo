#!/usr/bin/env python3
"""Package clb-moe128-joint-mem checkpoints with cut-matched causal 3..7g tables, optional 80/20 ck_100/ck_075
interpolation, 12-state RFC 3629 UTF-8 DFA, causal single-occurrence phrase memory + certified BPE
suppression (phrase_memory_v6), and optional MoE route mixing (top6_swap7_top7)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from phrase_memory_v6 import PHRASE_MEM_INFERENCE_ADDON
from utf8_dfa import build_utf8_dfa_tables

CUT_TABLE_MAP = {
    "ck_010": ("S1", 75840),
    "ck_025": ("S3", 189600),
    "ck_050": ("S6", 379200),
    "ck_075": ("R", 500000),
    "ck_100": ("R", 500000),
}


def package_cut(
    ck_dir: Path,
    tables_dir: Path,
    phrase_dir: Path | None,
    out_dir: Path,
    table_name: str,
    phrase_cap: int | None = None,
    interp_ck075_dir: Path | None = None,
    interp_alpha: float = 0.0,
    use_dfa: bool = True,
    route_mix_mode: str = "",
) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ck_dir.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", "modeling_picaro_v6.py"):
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
    cfg["route_mix_mode"] = str(route_mix_mode)
    if use_dfa:
        dfa_info = build_utf8_dfa_tables(out_dir / "tokenizer.json")
        cfg["dfa_num_states"] = int(dfa_info["next_state"].shape[0])
        cfg["dfa_unknown_idx"] = int(dfa_info["unknown_idx"])
        sd["dfa_next"] = torch.from_numpy(dfa_info["next_state"]).to(torch.int16)
        sd["dfa_allowed"] = torch.from_numpy(dfa_info["allowed"]).to(torch.bool)

    modeling_src = (SCRIPT_DIR / "modeling_picaro_v6.py").read_text(encoding="utf-8")
    if phrase_dir is not None and phrase_cap is not None:
        p_sf = phrase_dir / f"prefijo_{phrase_cap}.safetensors"
        p_js = phrase_dir / f"prefijo_{phrase_cap}.json"
        p_meta = json.loads(p_js.read_text(encoding="utf-8"))
        p_tensors = load_file(str(p_sf))
        for k, v in p_tensors.items():
            sd[k] = v.contiguous()
        cfg["model_type"] = "picaro_v6_phrase"
        cfg["br_records"] = int(p_meta["records"])
        cfg["br_edges"] = int(p_meta["edges"])
        cfg["auto_map"] = {
            "AutoConfig": "modeling_picaro_v6.PicaroV6PhraseConfig",
            "AutoModelForCausalLM": "modeling_picaro_v6.PicaroV6PhraseForCausalLM",
        }
        modeling_src = modeling_src + "\n" + PHRASE_MEM_INFERENCE_ADDON
    else:
        cfg["auto_map"] = {
            "AutoConfig": "modeling_picaro_v6.PicaroV6JointConfig",
            "AutoModelForCausalLM": "modeling_picaro_v6.PicaroV6JointForCausalLM",
        }

    (out_dir / "modeling_picaro_v6.py").write_text(modeling_src, encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    total_elems = sum(int(v.numel()) for v in sd.values())
    (out_dir / "memoria.json").write_text(
        json.dumps(
            {
                "tabla": table_name,
                "phrase_cap": phrase_cap,
                "interp_ck075_alpha": float(interp_alpha) if interp_ck075_dir is not None else 0.0,
                "use_utf8_dfa": bool(use_dfa),
                "route_mix_mode": route_mix_mode,
                "total_safetensors_elements": total_elems,
                **info,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[package] {out_dir.name} <- {table_name} phrase={phrase_cap} "
        f"interp={interp_alpha} route={route_mix_mode or 'single'} elements={total_elems:,}",
        flush=True,
    )
    return {"table": table_name, "total_elements": total_elems}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--phrase-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuts", default="ck_100")
    ap.add_argument("--interp-alpha", type=float, default=0.20)
    ap.add_argument("--route-mix", default="")
    ap.add_argument("--no-dfa", action="store_true")
    args = ap.parse_args()

    for c in [x.strip() for x in args.cuts.split(",") if x.strip()]:
        tab_name, cap = CUT_TABLE_MAP[c]
        interp_dir = (args.run / "ck_075") if (c == "ck_100" and args.interp_alpha > 0.0) else None
        package_cut(
            ck_dir=args.run / c,
            tables_dir=args.tables,
            phrase_dir=args.phrase_dir,
            out_dir=args.out / c,
            table_name=tab_name,
            phrase_cap=cap if args.phrase_dir is not None else None,
            interp_ck075_dir=interp_dir,
            interp_alpha=args.interp_alpha if c == "ck_100" else 0.0,
            use_dfa=not args.no_dfa,
            route_mix_mode=args.route_mix if c == "ck_100" else "",
        )


if __name__ == "__main__":
    main()
