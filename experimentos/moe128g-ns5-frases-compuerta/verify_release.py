#!/usr/bin/env python3
"""Verify the published Minigolfo evidence without running model code (PINS: moe128g-ns5-frases-compuerta)."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile, BadZipFile


# Pin the measured files independently of the kit's own integrity manifest.
# Format per cut: model-files manifest SHA256 and original lm-eval SHA256.
PINS = {
    "ck_010": ("4151da705b353561ab99ab00776e82a31105f92881a1617376263e3aa30eaea6",
               "3835652d0cace85bdb6e42a7a051812871fd553e4e7f22c9a4dc150cfdbce67c"),
    "ck_025": ("4fb109bc428345612bbac607665152f8cad2c03549029405a3bf814d441eb144",
               "8947ebba3207e8952dc2e48fdcdea668d6eafb63823c2a710f25319d23e8d978"),
    "ck_050": ("d7aa3409771623fa5a735e3fa5a965c630593e5f08e8c17f54f55c672cd99055",
               "c8f9ce523225ecc000e510451087fdb5e2b385eec76eff4a52f025411f34e6bc"),
    "ck_075": ("586957a0b825c42d7dd1a9d7dc6af25156ad2e2a8f19a7b96552740f859405a1",
               "1fca9f644ec3e4353983d8237b6974097108d820a0208ffe7f5500179cc4d6dd"),
    "ck_100": ("ba98c4be89889ddac2f850f431bf522f80f2c94ed01b25bca017ed5ef5fed8c5",
               "3ca2cc64022ac7b09691cb6498a9d6e658cb96f1450e9c89fa18acdca96b6dd5"),
}
COUNTS = {"es": 159, "ca": 117, "gl": 138, "eu": 186}
WEIGHTS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
NEURAL = "model-00001-of-00002.safetensors"
PHRASES = "model-00002-of-00002.safetensors"
STAGES = {"ck_025": (191_232, "ck_050"), "ck_050": (382_464, "ck_100")}
ROWS = 1024
BASE_FLOPS = 299_122_242_231_552_000
ESTIMATE = BASE_FLOPS + 2 * ROWS * 1000 * 300_000_000 + 6 * 600 * 764_992_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_package(kit, archive=None):
    manifest = read(kit / "checks.json")
    root = kit.resolve()
    for name, expected in manifest.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), f"Missing kit file {name}")
        require(sha(path) == expected, f"Kit digest mismatch for {name}")
    if archive:
        with ZipFile(archive) as z:
            files = [f for f in z.infolist() if not f.is_dir()]
            require(len(files) == len({f.filename for f in files}), "Duplicate ZIP entries")
            names = {f.filename for f in files}
            require(names == set(manifest) | {"checks.json"}, "Unexpected ZIP contents")
            for f in files:
                path = root / f.filename
                require(path.stat().st_size == f.file_size and path.read_bytes() == z.read(f),
                        f"ZIP differs from the kit for {f.filename}")


def check_model(kit, cut, models=None):
    folder = kit / "assets" / cut
    require(sha(folder / "hashes.json") == PINS[cut][0], f"{cut} model manifest changed")
    hashes = read(folder / "hashes.json")
    for name, digest in hashes.items():
        if name not in (NEURAL, PHRASES):
            path = (kit / "assets" if name == "tokenizer.json" else folder) / name
            require(sha(path) == digest, f"{cut} asset mismatch for {name}")
        if models:
            require(sha(models / cut / name) == digest, f"{cut} rebuilt file mismatch for {name}")
    config = read(folder / "config.json")
    expected_mode = "fixed" if cut in ("ck_010", "ck_025") else "full"
    require(config["readout_mode"] == expected_mode and config["pair_penalty"] == 7.0,
            f"{cut} unexpected gate mode or penalty")
    require(config["eos_token_id"] == 1 and config["max_position_embeddings"] == 1000,
            f"{cut} EOS or context mismatch")
    return hashes


def score(raw):
    cfg = raw["config"]
    args = cfg["model_args"]
    require(cfg.get("limit") is None and not cfg.get("samples"), "Partial evaluation")
    require(type(args["prefix_token_id"]) is int and args["prefix_token_id"] == 1,
            "The EOS prefix must be token 1")
    require(raw["max_length"] == 1000 and cfg["model_dtype"] == "torch.float32"
            and str(cfg["batch_size"]) == "2", "Unexpected evaluation settings")
    require(raw["lm_eval_version"] == "0.4.13" and raw["transformers_version"] == "4.57.6",
            "Unexpected evaluator version")
    scores = {}
    for lang, n in COUNTS.items():
        task = f"spanislm_bpb_{lang}"
        require(str(raw["versions"][task]) == "1.2", f"Wrong exam version for {lang}")
        counts = raw["n-samples"][task]
        require(counts["original"] == n and counts["effective"] == n, f"Incomplete {lang} exam")
        x = raw["results"][task]["bits_per_byte,none"]
        require(type(x) in (float, int) and math.isfinite(x) and x >= 0, f"Invalid {lang} BPB")
        scores[lang] = x
    return scores, sum(WEIGHTS[k] * v for k, v in scores.items())


def verify(kit, results, cut, models=None):
    hashes = check_model(kit, cut, models)
    summary = read(kit / "scores" / f"{cut}.json")
    require(summary["inputs"]["model"] == hashes, f"{cut} scored a different model")
    require(not summary["smoke"] and not summary["inputs"]["smoke"], f"{cut} smoke run")
    expected = PINS[cut][1]
    require(summary["sha256"] == expected, f"{cut} result digest changed")
    # Match the original bytes even when organizers rename the results.
    matches = [p for p in results.rglob("*.json")
               if p.is_file() and p.stat().st_size < 1_000_000 and sha(p) == expected]
    require(len(matches) == 1, f"Expected one original {cut} lm-eval JSON, found {len(matches)}")
    per_language, bpb = score(read(matches[0]))
    require(summary["by_language"] == per_language and abs(summary["weighted_bpb"] - bpb) < 1e-12,
            f"{cut} scores disagree")
    return bpb


def check_fits(kit, fits):
    for cut, (first, target) in STAGES.items():
        log = read(fits / f"gate-{cut}.json")
        require(log["cut"] == cut and log["first"] == first and log["rows"] == ROWS
                and log["params"] == 483 and log["seed"] == 101, f"Wrong {cut} metadata")
        require(len(log["history"]) == ROWS // 2 and
                all(len(step) == 3 and all(math.isfinite(x) for x in step)
                    for step in log["history"]), f"Incomplete {cut} fit")
        for name in (("ck_075", "ck_100") if target == "ck_100" else (target,)):
            check_model(kit, name)
            config = read(kit / "assets" / name / "config.json")
            require(log["ema"] == config["readout_weights"], f"{cut} EMA mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path, help="Extracted kit with checks.json")
    parser.add_argument("--results", required=True, type=Path, help="Directory of original lm-eval files")
    parser.add_argument("--archive", type=Path, help="Also compare the ZIP to the extracted kit")
    parser.add_argument("--models", type=Path, help="Also verify reconstructed model directories")
    parser.add_argument("--fits", type=Path, help="Check both gate fit logs against the scored EMA values")
    parser.add_argument("--cut", choices=(*PINS, "all"), default="all")
    args = parser.parse_args()
    check_package(args.kit, args.archive)
    for cut in PINS if args.cut == "all" else (args.cut,):
        value = verify(args.kit, args.results, cut, args.models)
        print(f"{cut}  600 documents  {value:.12f} BPB")
    print("Raw evidence verified. This check does not rerun inference.")
    if args.models:
        print("Rebuilt model hashes verified.")
    if args.fits:
        check_fits(args.kit, args.fits)
        print(f"Gate log metadata and exported EMA verified. Revised FLOP estimate = {ESTIMATE}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        sys.exit(f"Verification failed: {error}")
