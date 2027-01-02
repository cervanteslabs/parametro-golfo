"""Ajustar la compuerta en los dos tramos de entrenamiento. Requiere CUDA."""
import argparse
import copy
import gc
import sys
import time
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from gate import Gate, feature_pack
from verificar import HERE, read

sys.path.insert(0, str(HERE / "receta"))
from rebuild import BASE, REV, DATA, DREV, build, require as check_file, ROWS as START

WEIGHTS = {"es": .4, "ca": .2, "gl": .2, "eu": .2}
ROWS = 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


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


def train(out, cut, shard, gate, ema, opt):
    first = START[cut]
    path = Path(snapshot_download(BASE, revision=REV, token=False,
                                  allow_patterns=[cut + "/*"])) / cut
    check_file(path / "modeling_w7ngj.py",
               "9d2e1c4e34b3b51a3b02d75178c9ac00ad98a11e41899af65b1954c1b6bab2d3")
    check_file(path / "model.safetensors", read(HERE / "origen.json")[cut + "/model.safetensors"])
    index_path = out / (cut + ".safetensors")
    build(first, index_path, path / "tokenizer.json", cpu=False)
    net, info = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, use_safetensors=True,
        local_files_only=True, output_loading_info=True)
    require(not any(info.values()), "Base model did not load cleanly")
    net.requires_grad_(False).eval().cuda()
    index = load_file(index_path, device="cuda:0")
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
    exported = read(HERE / f"gate-{cut}.json")["ema"]
    measured = state(ema)
    diff = difference(measured, exported)
    result = dict(cut=cut, first=first, rows=ROWS, seconds=elapsed,
                  targets_s=ROWS * 1000 / elapsed, peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                  history=history, raw=state(gate), ema=measured, seed=101, max_abs_error=diff)
    with (out / f"gate-{cut}.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False)
    print(f"{cut} EMA max abs error = {diff:.12g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shard = Path(hf_hub_download(DATA, "data/train-00000-of-00004.parquet",
                                 revision=DREV, repo_type="dataset", token=False))
    check_file(shard, "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766")
    gate, ema, opt = initialize("cuda")
    for cut in ("ck_025", "ck_050"):
        train(args.out, cut, shard, gate, ema, opt)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
