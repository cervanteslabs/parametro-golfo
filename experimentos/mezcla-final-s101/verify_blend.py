#!/usr/bin/env python3
"""Verify the final 90/10 snapshot blend. Python 3.12, standard library only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile


MANIFEST = "4d4a8b6db3644e4e4212ae7e66d16f8e9bf8141e309d63d81a92670883a84dc1"
ARCHIVE = "c2422d96da8416af42d3d941b76692ca6013cf155e2e4a53391c0c7b385f7b32"
RAW = "5f097546fe2725012f1ab81cf7777857289eeef2ae001e2e7f1d3dbcf50985e0"
CAUSAL = "771fdc5bc72f32004e4ac1f090cc9fd5e543745fdf1aa37b74db8ac8301461c2"
TIME = "72b1e41d98e3450d753c573ef9fbfc735b2778e5bb4d639990d11208bcb755c4"
TRAJECTORY = "7f1a81fceed567d759d30a6ea7155d6a3111ff8def5d78a4a4d46d3c7e8d3516"
LANGUAGES = {"es": (159, .4), "ca": (117, .2), "gl": (138, .2), "eu": (186, .2)}
CURRENT = "model-00001-of-00002.safetensors"
PHRASES = "model-00002-of-00002.safetensors"
PREVIOUS = "earlier.safetensors"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == expected, f"SHA-256 mismatch for {path.name}")


def read(path, expected=None):
    if expected is not None:
        check(path, expected)
    return json.loads(path.read_bytes())


def verify_index(index):
    mapping = index["weight_map"]
    require(index["metadata"]["total_size"] == 12_526_117_132, "Wrong tensor payload size")
    require(set(mapping.values()) == {CURRENT, PREVIOUS, PHRASES}, "Wrong shard set")
    require({k for k, v in mapping.items() if v == PHRASES} ==
            {"offset", "position", "corpus", "invalid_bpe"}, "Wrong phrase buffers")
    current = {k for k, v in mapping.items() if v == CURRENT}
    old = {k for k, v in mapping.items() if v == PREVIOUS}
    # Share count tables only. Both networks retain their own learned n-gram gates.
    expected = {"previous." + k for k in current
                if not k.startswith("ng_") or k.startswith(("ng_g1.", "ng_g2.", "ng_gh."))}
    require(len(current) == 488 and len(old) == 463 and old == expected,
            "The 75% snapshot has missing, duplicated or misnamed tensors")


def verify_kit(kit, archive=None, model=None):
    files = read(kit / "checks.json", MANIFEST)
    for name, digest in files.items():
        check(kit / name, digest)
    if archive:
        check(archive, ARCHIVE)
        with ZipFile(archive) as z:
            names = set(files) | {"checks.json"}
            require(len(z.namelist()) == len(names) and set(z.namelist()) == names,
                    "Unexpected ZIP entries")
            for name in names:
                require(z.read(name) == (kit / name).read_bytes(), f"ZIP mismatch for {name}")
    folder = kit / "assets" / "ck_100"
    hashes = read(folder / "hashes.json")
    config = read(folder / "config.json")
    require(config["auto_map"]["AutoModelForCausalLM"] == "modeling_w7ngj.SnapshotBlend"
            and config["architectures"] == ["SnapshotBlend"], "Wrong architecture")
    require(config["readout_mode"] == "full" and config["pair_penalty"] == 7.0
            and config["max_position_embeddings"] == 1000 and config["eos_token_id"] == 1,
            "Wrong gate or context settings")
    verify_index(read(folder / "model.safetensors.index.json"))
    for name, digest in hashes.items():
        if not name.endswith(".safetensors"):
            check((folder.parent if name == "tokenizer.json" else folder) / name, digest)
        if model:
            check(model / name, digest)
    summary = read(kit / "scores" / "ck_100.json")
    require(not summary["smoke"] and not summary["inputs"]["smoke"], "Smoke result")
    require(summary["inputs"]["model"] == hashes and summary["sha256"] == RAW,
            "Result and checkpoint identities differ")
    return summary


def score(raw):
    cfg = raw["config"]
    prefix = cfg["model_args"]["prefix_token_id"]
    require(type(prefix) is int and prefix == 1, "Expected EOS prefix 1")
    require(cfg.get("limit") is None and not cfg.get("samples"), "Subset evaluation")
    require(raw["lm_eval_version"] == "0.4.13" and raw["transformers_version"] == "4.57.6"
            and cfg["model_dtype"] == "torch.float32" and str(cfg["batch_size"]) == "2"
            and raw["max_length"] == 1000, "Wrong evaluation setup")
    require(cfg["model_num_parameters"] == 1_428_458_812, "Unexpected registered parameter count")
    values = {}
    for lang, (n, _) in LANGUAGES.items():
        task = f"spanislm_bpb_{lang}"
        counts = raw["n-samples"][task]
        require(counts["effective"] == counts["original"] == n, f"Incomplete {lang} task")
        require(str(raw["versions"][task]) == "1.2", f"Wrong {lang} exam version")
        x = raw["results"][task]["bits_per_byte,none"]
        require(type(x) in (float, int) and math.isfinite(x) and x >= 0, f"Invalid {lang} score")
        values[lang] = x
    weighted = sum(values[k] * weight for k, (_, weight) in LANGUAGES.items())
    return values, weighted


def verify_logs(logs, evaluation_seconds):
    probe = read(logs / "blend-check.json", CAUSAL)
    elapsed = read(logs / "blend-time.json", TIME)["seconds"]
    require(0 <= probe["causal"] < .0005, "Causality log outside tolerance")
    require(0 <= probe["max_abs_probability_error"] < 1e-4, "Mixture log outside tolerance")
    require(0 < evaluation_seconds <= elapsed, "Inconsistent elapsed times")
    return probe, elapsed


def verify_selection(path):
    record = read(path, TRAJECTORY)
    panels = record["panels"]
    first = panels["screen"]
    choice = min(first, key=lambda k: first[k]["weighted_bpb"])
    require(choice == record["policy"] == "probability0.1", "Unexpected blend selection")
    for key in ("screen", "confirmation"):
        candidate, baseline = panels[key][choice], panels[key]["current"]
        require(candidate["documents"] == baseline["documents"] == 160, "Incomplete panel")
        require(candidate["weighted_bpb"] < baseline["weighted_bpb"] - .0005
                and all(candidate["by_language"][k] <= baseline["by_language"][k] + .001
                        for k in LANGUAGES), "Selection criteria failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path, help="Extracted original blend kit")
    parser.add_argument("--result", required=True, type=Path, help="Raw final lm-eval JSON file")
    parser.add_argument("--logs", required=True, type=Path, help="Folder with blend-check.json and blend-time.json")
    parser.add_argument("--archive", type=Path, help="Also compare the original ZIP")
    parser.add_argument("--model", type=Path, help="Also verify the original rebuilt three-shard ck_100 directory")
    parser.add_argument("--trajectory", type=Path, help="Also verify the selection log trajectory.json")
    args = parser.parse_args()
    summary = verify_kit(args.kit, args.archive, args.model)
    raw = read(args.result, RAW)
    values, bpb = score(raw)
    require(summary["by_language"] == values and abs(summary["weighted_bpb"] - bpb) < 1e-12,
            "Summary disagrees with raw results")
    seconds = float(raw["total_evaluation_time_seconds"])
    probe, elapsed = verify_logs(args.logs, seconds)
    if args.trajectory:
        verify_selection(args.trajectory)
        print("Selection verified on both training panels.")
    if args.model:
        print("Original reconstructed export verified, including all three tensor shards.")
    print("  ".join(f"{k} {v:.12f}" for k, v in values.items()))
    print(f"ck_100 only   600 documents   {bpb:.12f} weighted BPB")
    print(f"Recorded causal delta {probe['causal']}, max probability error {probe['max_abs_probability_error']}")
    print(f"Recorded time {seconds:.3f} s inside lm-eval, {elapsed:.3f} s overall.")
    print("Original evidence verified. This check does not repeat inference.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, BadZipFile) as exc:
        sys.exit(f"Verification failed: {exc}")
