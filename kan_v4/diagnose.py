"""Frozen-checkpoint KAN interventions on ck_100 (reads only the first 8 training rows)."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

from .train import OUT, SHA


@torch.inference_mode()
def main():
    data = Path("datos/train-00000-of-00004.parquet")
    if not data.exists():
        data = Path("../parametro-golfo/datos/train-00000-of-00004.parquet")
    with data.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    rows = torch.tensor(
        next(pq.ParquetFile(data).iter_batches(batch_size=8, columns=["tokens"]))
        .column(0)
        .to_pylist()
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = rows.to(device)
    net = AutoModelForCausalLM.from_pretrained(
        OUT / "ck_100", trust_remote_code=True
    ).to(device).eval()

    base_coeff = [b.coeff.clone() for b in net.blocks]
    base_coupling = [b.coupling.clone() for b in net.blocks]
    base_scale = [b.scale.clone() for b in net.blocks]
    base_kan_read = net.kan_read.clone()
    base_kan_ev = net.kan_evidence.clone()

    stats = []
    hooks = []

    def measure(block, args, output):
        z = output.float()
        stats.append(
            {
                "rms": z.square().mean().sqrt().item(),
                "over_inner": (z.abs() > 0.6).float().mean().item(),
                "over_outer": (z.abs() > 1.5).float().mean().item(),
                "over_three": (z.abs() > 3.0).float().mean().item(),
            }
        )

    for b in net.blocks:
        hooks.append(b.up.register_forward_hook(measure))

    def nll():
        return net(rows[:, :-1], targets=rows[:, 1:]).item()

    def restore():
        for i, b in enumerate(net.blocks):
            b.coeff.copy_(base_coeff[i])
            b.coupling.copy_(base_coupling[i])
            b.scale.copy_(base_scale[i])
        net.kan_read.copy_(base_kan_read)
        net.kan_evidence.copy_(base_kan_ev)

    result = {"learned": nll()}
    for h in hooks:
        h.remove()

    # 1. Remove cross-time partner product (Track B)
    for b in net.blocks:
        b.coupling.zero_()
        b.scale.zero_()
    result["zero_cross_term"] = nll()
    restore()

    # 2. Remove outer knots ±0.6 and ±1.5
    for b in net.blocks:
        b.coeff[3:].zero_()
    result["remove_outer_knots"] = nll()
    restore()

    # 3. Reset splines to even prior z^2/sqrt(2)
    for b in net.blocks:
        b.coeff.zero_()
        b.coeff[1].fill_(2.0**-0.5)
        b.coeff[2].fill_(-(2.0**-0.5))
    result["reset_even_prior"] = nll()
    restore()

    # 4. Reset splines to ReLU^2
    for b in net.blocks:
        b.coeff.zero_()
        b.coeff[1].fill_(1.0)
    result["reset_relu_squared"] = nll()
    restore()

    # 5. Rotate spline + cross parameters across layers
    for i, b in enumerate(net.blocks):
        j = (i + 1) % len(net.blocks)
        b.coeff.copy_(base_coeff[j])
        b.coupling.copy_(base_coupling[j])
        b.scale.copy_(base_scale[j])
    result["rotate_layers"] = nll()
    restore()

    # 6. Zero pre-readout residual KAN
    net.kan_read.zero_()
    result["zero_kan_read"] = nll()
    restore()

    # 7. Zero pointer count spline (delta3)
    net.kan_evidence.zero_()
    result["zero_kan_evidence"] = nll()
    restore()

    assert len(stats) == len(net.blocks)
    report = {
        "train_rows": [0, 7],
        "nats_per_token": result,
        "ffn_input_by_layer": stats,
    }
    print(json.dumps(report, indent=2), flush=True)
    (OUT.parent / "interventions.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
