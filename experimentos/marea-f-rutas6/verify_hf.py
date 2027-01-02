"""Independent FP32 checks on a packaged Marea checkpoint before evaluation.

Only pass a locally produced or reviewed package. This imports its modeling file.
The optional real rows come exclusively from the official training prefix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_inventory(path):
    result = {}
    mapping = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name in result or mapping.get(name) != file.name:
                    raise ValueError(f"Bad shard mapping: {name}")
                result[name] = math.prod(f.get_slice(name).get_shape())
    if set(result) != set(mapping):
        raise ValueError("Missing or unexpected tensor")
    return result


@torch.inference_mode()
def inspect(net, x, point):
    """Report maximum *absolute* differences over the entire vocabulary."""
    altered = x.clone()
    altered[:, point:] = torch.randint(2, 16384, altered[:, point:].shape, device=x.device)
    pred = net(x, labels=x)
    y = pred.logits
    target = -y[:, :-1].gather(-1, x[:, 1:, None]).mean()
    assert y.dtype == torch.float32 and y.shape == (*x.shape, 16384)
    result = {"shape": list(x.shape), "cut": point,
              "finite": bool(y.isfinite().all() and pred.loss.isfinite()),
              "logsumexp_err": float(y.logsumexp(-1).abs().amax()),
              "loss_err": float((pred.loss - target).abs())}

    def diff(a, b):
        return float((a - b).abs().amax())

    result["future_diff"] = diff(y[:, :point], net(altered).logits[:, :point])
    result["batch_diff"] = diff(y[:1], net(x[:1]).logits)
    result["order_diff"] = diff(y, net(x.flip(0)).logits.flip(0))
    result["repeat_diff"] = diff(y, net(x).logits)
    result["truncated_diff"] = diff(y[:, :point], net(x[:, :point]).logits)
    result["memory_effect"] = diff(y, net(x, neural_only=True).logits)
    result["ok"] = (result["finite"] and result["logsumexp_err"] < 1e-5
                    and result["future_diff"] < 1e-5 and result["batch_diff"] < 5e-5
                    and result["order_diff"] < 5e-5 and result["repeat_diff"] < 1e-5
                    and result["loss_err"] < 1e-5 and result["truncated_diff"] < 1e-4)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-code", type=Path, default=Path(__file__).with_name("modeling_marea.py"))
    parser.add_argument("--reader", type=Path, help="Optional reviewed readout extension")
    args = parser.parse_args()
    folder = args.checkpoint.resolve()
    source = args.model_code.read_bytes()
    if args.reader:
        source = (source.rstrip()+b"\n\n"+args.reader.read_bytes().rstrip()+
                  b"\n\n\nclass IberiaMareaLector(ReadoutMixin, IberiaMareaForCausalLM):\n    pass\n")
    if (folder/"modeling_marea.py").read_bytes() != source:
        raise ValueError("HF module does not match the reviewed local file")
    if sha(folder/"tokenizer.json") != sha(Path("tokenizer/spanislm-16k-baseline/tokenizer.json")):
        raise ValueError("Tokenizer differs from official copy")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(123)
    items = tensor_inventory(folder)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    net, info = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True,
        dtype=torch.float32, output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(info)
    net = net.to(args.device).eval()
    assert len(tokenizer) == net.config.vocab_size == 16384
    assert net.config.max_position_embeddings == 1000
    assert net.memory.keys.numel() == net.config.memory_groups > 0
    assert net.memory.values.numel() == net.config.memory_values > 0
    result = {
        "path": folder.name, "torch": torch.__version__, "device": str(args.device),
        "gpu": torch.cuda.get_device_name() if str(args.device).startswith("cuda") else None,
        "max_length": net.config.max_position_embeddings, "prefix_token_id": 1,
        "rows": net.config.memory_rows, "tensors": len(items),
        "elements": sum(items.values()), "parameters": sum(p.numel() for p in net.parameters()),
        "dictionary": sum(items["memory."+k] for k in ("keys", "ends", "values")),
        "modeling_sha256": sha(folder/"modeling_marea.py"),
    }
    result["lexical_elements"] = sum(items[k] for k in getattr(net.config, "lexical_shapes", {}))
    result["other_buffers"] = (result["elements"] - result["parameters"] - result["dictionary"]
                               - result["lexical_elements"])
    x = torch.randint(2, 16384, (4, 128), device=args.device)
    result["synthetic"] = inspect(net, x, 64)
    result["ok"] = result["synthetic"]["ok"]
    if args.tokens:
        from train import TOKENS_SHA
        if sha(args.tokens) != TOKENS_SHA:
            raise ValueError("Training token digest mismatch")
        src = np.memmap(args.tokens, mode="r", dtype="<u2").reshape(-1, 1001)
        x = torch.tensor(src[[4, 17, 26, 51], :128].astype("int64"), device=args.device)
        x[:, 0] = 1
        x[:, 39] = 1
        result["training"] = inspect(net, x, 64)
        result["ok"] &= result["training"]["ok"] and result["training"]["memory_effect"] > 0.001
        full = torch.tensor(src[[21], :1000].astype("int64"), device=args.device)
        result["context"] = inspect(net, full, 500)
        result["ok"] &= result["context"]["ok"]
    if str(args.device).startswith("cuda"):
        result["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    print(json.dumps(result, indent=2))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if not result["ok"]:
        raise SystemExit("Failed checkpoint checks")


if __name__ == "__main__":
    main()
