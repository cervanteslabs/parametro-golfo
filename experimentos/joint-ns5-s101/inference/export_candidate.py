#!/usr/bin/env python3
"""Composable, switchable inference exporter for joint-ns5-v1 (I, P, C).

Transforms a plain packed Gen27W7NGJ checkpoint (from train_w7ng.py + empaqueta_ngj.py)
into a self-contained Hugging Face checkpoint with switchable:
  - I: Same-run 0.80 * EMA_100 + 0.20 * EMA_075 FP32 interpolation on W7 learned parameters ONLY
       (excluding the 5 joint gate tensors ng_g1/ng_g2/ng_gh and all buffers/tables; asserts
       exact 714,224,790 W7 scalars). Only allowed for ck_100, interpolated BEFORE adding tables.
  - P: Baciyelmo v2 phrase & lexical memory buffers from fj-blanco/baciyelmo-v2@65001e7,
       SHA-256 verified against recipe.py:PHRASE_SHA, exported as a two-shard HF checkpoint.
  - C: Parameter-free causal prefix calibration (prefix_calibrate), enabled via config flag.

When all switches are off, the exported checkpoint reproduces the plain model identically.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from modeling_joint_ns5 import Gen27W7NGJPlusConfig, Gen27W7NGJPlusForCausalLM  # noqa: E402

CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
TABLA_CORTE = {"ck_010": "S1", "ck_025": "S3", "ck_050": "S6", "ck_075": "R", "ck_100": "R"}
MAX_ROWS_P = {"ck_010": 76_480, "ck_025": 191_232, "ck_050": 382_464, "ck_075": 500_000, "ck_100": 500_000}

PHRASES_REPO = "fj-blanco/baciyelmo-v2"
PHRASE_REVISION = "65001e7060dc4255c281f3dfadb1f6f6592c1c2c"
CORE_FILE = "model-00001-of-00002.safetensors"
PHRASE_FILE = "model-00002-of-00002.safetensors"
PHRASE_SHA = {
    "ck_010": "e8f9f6dae0f96125cbae89cca51d85d7240ba92ddca0dca56e68c603b0f4bc01",
    "ck_025": "673fe20124ac1c94b3273e04184b8157d4ae33486485509cd9c07823b752f516",
    "ck_050": "5a94e824fda14be3ce68a5d071f8730dcecc0dfba3a8ad511bc05ec385683e51",
    "ck_075": "a0fe077e47421213ab1e3f898c9ae06fe29b4ffdf98fd419a73b2258b9372fa9",
    "ck_100": "a0fe077e47421213ab1e3f898c9ae06fe29b4ffdf98fd419a73b2258b9372fa9",
}
GATE_PARAM_NAMES = frozenset({
    "ng_g1.weight",
    "ng_g1.bias",
    "ng_g2.weight",
    "ng_g2.bias",
    "ng_gh.weight",
})
EXPECTED_W7_SCALARS = 714_224_790
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_sha(path: Path, expected: str) -> Path:
    got = sha256_file(path)
    if got != expected:
        raise ValueError(f"SHA256 mismatch for {path}: got {got}, expected {expected}")
    return path


def fetch_verified(url: str, dest: Path, expected_sha: str) -> Path:
    if dest.exists():
        return verify_sha(dest, expected_sha)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                temp = Path(out.name)
                digest = hashlib.sha256()
                with urlopen(url, timeout=180) as src:
                    while block := src.read(4 << 20):
                        out.write(block)
                        digest.update(block)
            if digest.hexdigest() != expected_sha:
                raise ValueError(f"Wrong digest for {dest.name}: {digest.hexdigest()}")
            os.replace(temp, dest)
            return dest
        except (OSError, ValueError, http.client.HTTPException) as err:
            if temp is not None:
                temp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            print(f"Retrying {dest.name} after {type(err).__name__}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def fetch_phrase_shard(cache_dir: Path, cut: str) -> Path:
    source_cut = "ck_075" if cut == "ck_100" else cut
    if MAX_ROWS_P[source_cut] != MAX_ROWS_P[cut] or PHRASE_SHA[source_cut] != PHRASE_SHA[cut]:
        raise ValueError(f"Mismatched phrase prefix for {cut}")
    url = f"https://huggingface.co/{PHRASES_REPO}/resolve/{PHRASE_REVISION}/{source_cut}/{PHRASE_FILE}"
    return fetch_verified(url, cache_dir / "baciyelmo_v2" / f"{source_cut}.safetensors", PHRASE_SHA[cut])


def derive_w7_param_whitelist(cfg_dict: dict, expected_scalars: int | None = EXPECTED_W7_SCALARS) -> tuple[list[str], dict[str, tuple[int, ...]], int]:
    """Derive W7 learned parameter whitelist from named_parameters() on a meta model."""
    unused = {"_name_or_path", "model_type", "auto_map", "architectures", "transformers_version"}
    fields = {k: v for k, v in cfg_dict.items() if k not in unused}
    fields["use_phrase_memory"] = False
    fields["br_records"] = 0
    fields["br_edges"] = 0
    cfg = Gen27W7NGJPlusConfig(**fields)
    with torch.device("meta"):
        model = Gen27W7NGJPlusForCausalLM(cfg)
    all_params = list(model.named_parameters())
    gate_found = {n for n, _ in all_params if n.startswith("ng_")}
    if gate_found != GATE_PARAM_NAMES:
        raise ValueError(f"Unexpected ng_* parameter set: {sorted(gate_found)}")
    whitelist: list[str] = []
    shapes: dict[str, tuple[int, ...]] = {}
    total_scalars = 0
    for name, param in all_params:
        if name in GATE_PARAM_NAMES:
            continue
        whitelist.append(name)
        shapes[name] = tuple(param.shape)
        total_scalars += param.numel()
    if expected_scalars is not None and total_scalars != expected_scalars:
        raise ValueError(f"W7 whitelist scalar mismatch: got {total_scalars}, expected {expected_scalars}")
    return whitelist, shapes, total_scalars


@torch.no_grad()
def interpolate_w7_state(
    state_100: dict[str, torch.Tensor],
    ck_075_weights: Path,
    cfg_dict: dict,
    *,
    alpha: float = 0.80,
    expected_scalars: int | None = EXPECTED_W7_SCALARS,
) -> tuple[dict[str, torch.Tensor], int]:
    """Form alpha * EMA_100 + (1 - alpha) * EMA_075 in FP32 on W7 learned parameters ONLY.

    Preserves the 5 joint gate tensors and all buffers byte-identical from state_100.
    Run BEFORE adding n-gram or phrase tables to keep RAM low.
    """
    whitelist, shapes, expected_total = derive_w7_param_whitelist(cfg_dict, expected_scalars=expected_scalars)
    blended = dict(state_100)
    beta = 1.0 - alpha
    scalar_count = 0
    with safe_open(str(ck_075_weights), framework="pt", device="cpu") as f75:
        keys_75 = set(f75.keys())
        for name in whitelist:
            if name not in blended or name not in keys_75:
                raise ValueError(f"Missing W7 parameter {name} in state_100 or ck_075")
            cur = blended[name]
            old = f75.get_tensor(name)
            if tuple(cur.shape) != shapes[name] or tuple(old.shape) != shapes[name]:
                raise ValueError(f"Shape mismatch on {name}: {cur.shape} vs {old.shape} vs {shapes[name]}")
            if cur.dtype != torch.float32 or old.dtype != torch.float32:
                raise ValueError(f"Expected FP32 on {name}, got {cur.dtype} and {old.dtype}")
            blended[name] = (alpha * cur + beta * old).contiguous()
            scalar_count += cur.numel()
    if scalar_count != expected_total:
        raise ValueError(f"Blended scalar mismatch: {scalar_count} vs {expected_total}")
    return blended, scalar_count


def read_phrase_meta(phrase_path: Path) -> tuple[int, int, int]:
    """Inspect verified phrase shard without duplicating buffers: returns (records, edges, pivot)."""
    with safe_open(str(phrase_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if keys != {"br_index", "br_edges", "br_flags", "br_bpe"}:
            raise ValueError(f"Unexpected tensors in phrase shard {phrase_path}: {sorted(keys)}")
        br_index = f.get_tensor("br_index")
        br_edges = f.get_tensor("br_edges")
        br_flags = f.get_tensor("br_flags")
        br_bpe = f.get_tensor("br_bpe")
        if br_index.dtype != torch.int64 or br_edges.dtype != torch.int64:
            raise ValueError("Expected int64 br_index and br_edges")
        if br_flags.dtype != torch.uint8 or br_bpe.dtype != torch.uint8:
            raise ValueError("Expected uint8 br_flags and br_bpe")
        n_records = int(br_index.numel())
        n_edges = int(br_edges.numel())
        unsigned = br_index.numpy().view("uint64")
        pivot = int(unsigned.searchsorted(1 << 63))
        if not 0 < pivot < n_records:
            raise ValueError(f"Invalid br_pivot={pivot} for n_records={n_records}")
    return n_records, n_edges, pivot


def write_json_atomic(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def export_cut(
    raw_ck_dir: Path,
    cut: str,
    dst_dir: Path,
    *,
    tables_dir: Path | None = None,
    ck_075_dir: Path | None = None,
    use_interp: bool = False,
    interp_alpha: float = 0.80,
    use_phrase: bool = False,
    phrase_shard: Path | None = None,
    phrase_cache: Path | None = None,
    use_calibration: bool = False,
    calibration_mode: str = "full",
    eval_row_isolated: bool = False,
    expected_w7_scalars: int | None = EXPECTED_W7_SCALARS,
    tokenizer_path: Path | None = None,
) -> dict:
    """Export one cut with composable I, P, C switches."""
    if dst_dir.exists():
        raise FileExistsError(f"Choose an empty destination directory: {dst_dir}")
    if use_interp and cut != "ck_100":
        raise ValueError("Interpolation (I) is only permitted on ck_100")
    if use_interp and ck_075_dir is None:
        raise ValueError("Interpolation (I) requires ck_075_dir from the same arm")

    cfg_raw = json.loads((raw_ck_dir / "config.json").read_text(encoding="utf-8"))
    tok_src = tokenizer_path or (raw_ck_dir / "tokenizer.json")
    if tokenizer_path is not None or cfg_raw.get("vocab_size") == 16384:
        verify_sha(tok_src, TOKENIZER_SHA256)

    # 1. Load raw model weights (before adding count tables if raw checkpoint has none).
    raw_weights_path = raw_ck_dir / "model.safetensors"
    if not raw_weights_path.is_file():
        raise FileNotFoundError(f"Expected single-file weights at {raw_weights_path}")
    state = load_file(str(raw_weights_path), device="cpu")

    # 2. Optional I: interpolate W7 learned parameters BEFORE adding count/phrase tables.
    interpolated_scalars = 0
    if use_interp:
        w75_path = ck_075_dir / "model.safetensors"
        state, interpolated_scalars = interpolate_w7_state(
            state,
            w75_path,
            cfg_raw,
            alpha=interp_alpha,
            expected_scalars=expected_w7_scalars,
        )

    # 3. Attach joint count tables if tables_dir is provided (otherwise assume already packed in raw_ck_dir).
    tabla_info = None
    tabla_name = None
    if tables_dir is not None:
        tabla_name = TABLA_CORTE[cut]
        tabs = torch.load(tables_dir / f"{tabla_name}.pt", map_location="cpu", weights_only=True)
        tabla_info = json.loads((tables_dir / f"{tabla_name}.json").read_text(encoding="utf-8"))
        for k, v in tabs.items():
            state[k] = v.contiguous()
        cfg_raw["ngram_sizes"] = tabla_info["sizes"]

    # 4. Prepare config with exact switches and auto_map.
    unused = {"_name_or_path", "model_type", "auto_map", "architectures", "transformers_version"}
    cfg_fields = {k: v for k, v in cfg_raw.items() if k not in unused}
    cfg_fields["use_phrase_memory"] = bool(use_phrase)
    cfg_fields["use_prefix_calibration"] = bool(use_calibration)
    cfg_fields["prefix_calibration_mode"] = str(calibration_mode)
    cfg_fields["eval_row_isolated"] = bool(eval_row_isolated)
    cfg_fields["final_weight_average"] = [round(interp_alpha, 4), round(1.0 - interp_alpha, 4)] if use_interp else None

    phrase_meta = None
    if use_phrase:
        if phrase_shard is None:
            if phrase_cache is None:
                raise ValueError("Provide either phrase_shard or phrase_cache when use_phrase=True")
            phrase_shard = fetch_phrase_shard(phrase_cache, cut)
        else:
            if cut in PHRASE_SHA and cfg_raw.get("vocab_size") == 16384:
                verify_sha(phrase_shard, PHRASE_SHA[cut])
        n_records, n_edges, pivot = read_phrase_meta(phrase_shard)
        cfg_fields.update(
            {
                "br_records": n_records,
                "br_edges": n_edges,
                "br_pivot": pivot,
                "br_rows": MAX_ROWS_P[cut],
                "br_source": f"{PHRASES_REPO}@{PHRASE_REVISION}",
                "br_sha256": PHRASE_SHA[cut] if cfg_raw.get("vocab_size") == 16384 else sha256_file(phrase_shard),
            }
        )
        phrase_meta = {"records": n_records, "edges": n_edges, "pivot": pivot, "rows": MAX_ROWS_P[cut]}
    else:
        cfg_fields.update(
            {
                "br_records": 0,
                "br_edges": 0,
                "br_pivot": 0,
                "br_rows": 0,
                "br_source": None,
                "br_sha256": None,
            }
        )

    cfg = Gen27W7NGJPlusConfig(**cfg_fields)
    cfg.architectures = ["Gen27W7NGJPlusForCausalLM"]
    cfg.auto_map = {
        "AutoConfig": "modeling_joint_ns5.Gen27W7NGJPlusConfig",
        "AutoModelForCausalLM": "modeling_joint_ns5.Gen27W7NGJPlusForCausalLM",
    }

    # 5. Atomic materialization.
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst_dir.parent) as tmpdir:
        tmp = Path(tmpdir) / "export"
        tmp.mkdir()
        core_bytes = sum(t.numel() * t.element_size() for t in state.values())
        if use_phrase:
            assert phrase_shard is not None
            save_file(state, str(tmp / CORE_FILE), metadata={"format": "pt"})
            try:
                os.link(phrase_shard, tmp / PHRASE_FILE)
            except OSError:
                shutil.copyfile(phrase_shard, tmp / PHRASE_FILE)
            with safe_open(str(phrase_shard), framework="pt", device="cpu") as pf:
                phrase_keys = list(pf.keys())
                phrase_bytes = sum(pf.get_tensor(k).numel() * pf.get_tensor(k).element_size() for k in phrase_keys)
            weight_map = {k: CORE_FILE for k in state}
            for k in phrase_keys:
                weight_map[k] = PHRASE_FILE
            write_json_atomic(
                tmp / "model.safetensors.index.json",
                {
                    "metadata": {"total_size": core_bytes + phrase_bytes},
                    "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
                },
            )
            exported_elements = sum(t.numel() for t in state.values())
            with safe_open(str(phrase_shard), framework="pt", device="cpu") as pf:
                exported_elements += sum(pf.get_tensor(k).numel() for k in pf.keys())
        else:
            save_file(state, str(tmp / "model.safetensors"), metadata={"format": "pt"})
            exported_elements = sum(t.numel() for t in state.values())

        cfg.to_json_file(tmp / "config.json", use_diff=False)
        shutil.copyfile(tok_src, tmp / "tokenizer.json")
        write_json_atomic(
            tmp / "tokenizer_config.json",
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "clean_up_tokenization_spaces": False,
            },
        )
        shutil.copyfile(HERE / "modeling_joint_ns5.py", tmp / "modeling_joint_ns5.py")
        if tabla_info is not None:
            write_json_atomic(tmp / "memoria.json", {"tabla": tabla_name, **tabla_info})
        elif (raw_ck_dir / "memoria.json").is_file():
            shutil.copyfile(raw_ck_dir / "memoria.json", tmp / "memoria.json")

        # Copy Apache-2.0 license and attribution notices.
        for notice_src, notice_dst in (
            (REPO_ROOT / "LICENSE", "LICENSE"),
            (EXP_DIR / "NOTICE", "NOTICE"),
            (EXP_DIR / "NOTICE-joint267", "NOTICE-joint267"),
            (EXP_DIR / "NOTICE-baciyelmo-v2", "NOTICE-baciyelmo-v2"),
            (EXP_DIR / "NOTICE-megafusion275", "NOTICE-megafusion275"),
            (EXP_DIR / "NOTICE-moe128-memoria", "NOTICE-moe128-memoria"),
            (EXP_DIR / "NOTICE-ns5", "NOTICE-ns5"),
        ):
            if notice_src.is_file():
                shutil.copyfile(notice_src, tmp / notice_dst)

        tmp.rename(dst_dir)

    return {
        "cut": cut,
        "dst": str(dst_dir),
        "use_interp": use_interp,
        "interpolated_scalars": interpolated_scalars,
        "use_phrase": use_phrase,
        "phrase_meta": phrase_meta,
        "use_calibration": use_calibration,
        "calibration_mode": calibration_mode if use_calibration else None,
        "eval_row_isolated": eval_row_isolated,
        "exported_elements": exported_elements,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix-run", type=Path, required=True, help="Directory containing ck_010, ck_025, ck_050")
    ap.add_argument("--arm-run", type=Path, required=True, help="Directory containing ck_075, ck_100, resumen.json")
    ap.add_argument("--tables", type=Path, required=True, help="Directory containing S1.pt, S3.pt, S6.pt, R.pt")
    ap.add_argument("--out", type=Path, required=True, help="Fresh destination directory for exported HF checkpoints")
    ap.add_argument("--cuts", default="ck_010,ck_025,ck_050,ck_075,ck_100")
    ap.add_argument("--phrase-cache", type=Path, default=None, help="Cache dir for verified Baciyelmo v2 shards")
    ap.add_argument("--interp", action="store_true", help="Enable 0.80/0.20 W7 interpolation on ck_100")
    ap.add_argument("--phrase", action="store_true", help="Enable Baciyelmo v2 phrase & lexical memory (P)")
    ap.add_argument("--calibrate", action="store_true", help="Enable causal prefix calibration (C)")
    ap.add_argument("--calibrate-mode", default="full", choices=("full", "temp", "repeat"))
    ap.add_argument("--row-isolated", action="store_true", help="Enable fixed-window row-isolated FP32 eval")
    args = ap.parse_args()

    cuts = [c.strip() for c in args.cuts.split(",") if c.strip()]
    for c in cuts:
        if c not in CUTS:
            raise ValueError(f"Unknown cut: {c}")

    summary = []
    for cut in cuts:
        src_run = args.prefix_run if cut in ("ck_010", "ck_025", "ck_050") else args.arm_run
        info = export_cut(
            src_run / cut,
            cut,
            args.out / cut,
            tables_dir=args.tables,
            ck_075_dir=(args.arm_run / "ck_075") if (args.interp and cut == "ck_100") else None,
            use_interp=(args.interp and cut == "ck_100"),
            use_phrase=args.phrase,
            phrase_cache=args.phrase_cache,
            use_calibration=args.calibrate,
            calibration_mode=args.calibrate_mode,
            eval_row_isolated=args.row_isolated,
        )
        summary.append(info)
        print("EXPORTED:", json.dumps(info), flush=True)

    resumen_src = args.arm_run / "resumen.json"
    if resumen_src.is_file():
        shutil.copyfile(resumen_src, args.out / "resumen.json")
    write_json_atomic(args.out / "export_manifest.json", {"cuts": summary})


if __name__ == "__main__":
    main()
