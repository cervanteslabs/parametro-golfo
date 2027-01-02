#!/usr/bin/env python3
"""Reproduce the two in-order calibration stages against the frozen public model."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch

from gate import Gate, feature_pack
from verify_release import (ESTIMATE, NEURAL, PHRASES, ROWS, STAGES, WEIGHTS,
                            check_model, read, require, sha)


SOURCE = ("Pablosc528/minigolfo-moe128-memoria-conjunta-s101",
          "ck_100/modeling_w7ngj.py", "b5e20944bd8478e69000e213cde74d63394693f4",
          "model", "9d2e1c4e34b3b51a3b02d75178c9ac00ad98a11e41899af65b1954c1b6bab2d3")
DATA = ("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
        "afaac338583a34e7437504a26f2bfb12f7424285", "dataset",
        "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766")


def pinned_file(spec, local, offline):
    repo, name, rev, kind, expected = spec
    if local is None:
        from huggingface_hub import hf_hub_download
        local = Path(hf_hub_download(repo, name, revision=rev, repo_type=kind,
                                     token=False, local_files_only=offline))
    require(sha(local) == expected, f"Hash mismatch for {repo}/{name}")
    return local


def base_config(config):
    # Undo the export-only additions. None of the learned gate values enter the base.
    cfg = config.copy()
    for key in ("prefix_policy", "pair_penalty", "readout_mode", "readout_weights"):
        del cfg[key]
    return cfg


def frozen_base(folder, source, out):
    from transformers import AutoModelForCausalLM
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        base = Path(tmp) / (folder.name + "_base")
        base.mkdir()
        try:
            os.link(folder / NEURAL, base / "model.safetensors")
        except OSError:
            shutil.copyfile(folder / NEURAL, base / "model.safetensors")
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(folder / name, base / name)
        cfg = base_config(read(folder / "config.json"))
        (base / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        code = base / "modeling_w7ngj.py"
        shutil.copyfile(source, code)
        require(sha(code) == SOURCE[-1], "Base code mismatch")
        net, info = AutoModelForCausalLM.from_pretrained(
            base.resolve(), trust_remote_code=True, local_files_only=True,
            use_safetensors=True, output_loading_info=True)
        require(not any(info.values()), "Base model did not load cleanly")
        return net.requires_grad_(False).eval().cuda()


def row_weights(languages, device):
    return torch.tensor([WEIGHTS[k] / (.7 if k == "es" else .1) for k in languages],
                        device=device)


def training_data(shard, first, device="cuda"):
    import numpy as np
    import pyarrow.parquet as pq
    group, offset = divmod(first, 10_000)
    with pq.ParquetFile(shard) as file:
        start = sum(file.metadata.row_group(i).num_rows for i in range(group))
        require(start + offset == first, "Unexpected training row groups")
        rows = file.read_row_groups([group], columns=["tokens", "lang"]).slice(offset, ROWS)
    data = torch.tensor(np.stack(rows["tokens"].to_pylist()), device=device, dtype=torch.long)
    require(data.shape == (ROWS, 1001), "Incomplete training rows")
    return data, row_weights(rows["lang"].to_pylist(), device)


def initialize(device):
    torch.manual_seed(101)
    gate = Gate().to(device)
    require(sum(p.numel() for p in gate.parameters()) == 483, "Unexpected gate size")
    ema = copy.deepcopy(gate).requires_grad_(False)
    opt = torch.optim.AdamW(gate.parameters(), lr=.004, weight_decay=.01)
    return gate, ema, opt


def update(net, index, gate, ema, opt, x, weights):
    ids = x[:, :-1].contiguous()
    target = x[:, 1:, None]
    with torch.no_grad():
        lp = net(input_ids=ids).logits
        pack = feature_pack(ids, lp, index)
        ref_loss = -gate(lp, pack, "fixed").gather(2, target).mean()
    opt.zero_grad(set_to_none=True)
    loss = -gate(lp, pack).gather(2, target).squeeze(-1).mean(1)
    obj = (loss * weights).mean()
    obj.backward()
    grad = torch.nn.utils.clip_grad_norm_(gate.parameters(), .1, error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        for m, p in zip(ema.parameters(), gate.parameters(), strict=True):
            m.lerp_(p, .02)
    return [float(loss.detach().mean()), float(ref_loss), float(grad)]


def state(model):
    return {k: v.cpu().tolist() for k, v in model.state_dict().items()}


def difference(found, expected):
    require(found.keys() == expected.keys(), "Gate parameter names differ")
    errors = []
    for k in expected:
        a = torch.tensor(found[k], dtype=torch.float64)
        b = torch.tensor(expected[k], dtype=torch.float64)
        require(a.shape == b.shape, f"Gate shape mismatch for {k}")
        errors.append(float((a - b).abs().max()))
    return max(errors)


def train(args, cut, source, shard, gate, ema, opt):
    from safetensors.torch import load_file
    first, target_cut = STAGES[cut]
    folder = args.models / cut
    net = frozen_base(folder, source, args.out)
    index = load_file(folder / PHRASES, device="cuda:0")
    inputs, weights = training_data(shard, first)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    history = []
    for i, x in enumerate(inputs.split(2)):
        history.append(update(net, index, gate, ema, opt, x, weights[i*2:i*2+2]))
        if i % 100 == 0:
            print(f"{cut} batch {i+1}/{ROWS//2}", flush=True)
    elapsed = time.monotonic() - start
    exported = read(args.kit / "assets" / target_cut / "config.json")["readout_weights"]
    measured = state(ema)
    diff = difference(measured, exported)
    result = dict(cut=cut, first=first, rows=ROWS, seconds=elapsed,
                  targets_s=ROWS * 1000 / elapsed, peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                  history=history, raw=state(gate), ema=measured, seed=101,
                  estimated_bound=ESTIMATE, params=483, compared_to=target_cut, max_abs_error=diff)
    with (args.out / f"gate-{cut}.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False)
    print(f"{cut} vs. {target_cut} EMA max abs error = {diff:.12g}", flush=True)
    return diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path, help="Extracted kit")
    parser.add_argument("--models", required=True, type=Path, help="Rebuilt ck_025 and ck_050")
    parser.add_argument("--out", required=True, type=Path, help="New directory for independent fits")
    parser.add_argument("--offline", action="store_true", help="Use only local files and cache")
    parser.add_argument("--source", type=Path, help="Local copy of upstream ck_100/modeling_w7ngj.py")
    parser.add_argument("--shard", type=Path, help="Local copy of official first training shard")
    parser.add_argument("--require-exact", action="store_true", help="Fail if any EMA value differs")
    args = parser.parse_args()
    require(not args.out.exists(), "Use a fresh output directory")
    require(torch.cuda.is_available(), "Calibration needs a CUDA GPU")
    require(ESTIMATE < 300_000_000_000_000_000, "Training estimate over budget")
    for cut in STAGES:
        check_model(args.kit, cut, args.models)
    check_model(args.kit, "ck_100")
    source = pinned_file(SOURCE, args.source, args.offline)
    shard = pinned_file(DATA, args.shard, args.offline)
    args.out.mkdir(parents=True)
    gate, ema, opt = initialize("cuda")
    errors = []
    for cut in STAGES:
        errors.append(train(args, cut, source, shard, gate, ema, opt))
        gc.collect()
        torch.cuda.empty_cache()
    if args.require_exact and any(errors):
        raise SystemExit("EMA values differ. See both saved fits for details.")


if __name__ == "__main__":
    main()
