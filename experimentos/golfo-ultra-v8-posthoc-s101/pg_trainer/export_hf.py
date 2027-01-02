"""Exportación y comprobación de paridad con Hugging Face."""
import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
TOKENIZER = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"


def export_model_hf(model, ckpt_dir, eval_max_pos: int, rope_scaling: dict | None = None) -> Path:
    from pg_trainer.model_golfo_ultra import export_golfo_ultra_hf
    return export_golfo_ultra_hf(model, ckpt_dir, eval_max_pos)


def save_tokenizer(ckpt_dir: Path) -> None:
    """The official tokenizer.json byte for byte (same sha256) plus minimal configs that load identically in
    transformers 4.57 and 5.x (5.x save_pretrained re-serialises tokenizer.json and writes
    tokenizer_class=TokenizersBackend, which 4.57 cannot load)."""
    ckpt_dir = Path(ckpt_dir)
    shutil.copyfile(TOKENIZER, ckpt_dir / "tokenizer.json")
    (ckpt_dir / "tokenizer_config.json").write_text(json.dumps(
        {"bos_token": "<bos>", "eos_token": "<eos>", "clean_up_tokenization_spaces": False,
         "tokenizer_class": "PreTrainedTokenizerFast"}, indent=2) + "\n")
    (ckpt_dir / "special_tokens_map.json").write_text(json.dumps(
        {"bos_token": "<bos>", "eos_token": "<eos>"}, indent=2) + "\n")


@contextmanager
def _fp32_exact():
    m, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = m, c
        torch.set_float32_matmul_precision(prec)


@torch.no_grad()
def verify_hf_parity(model, ckpt_dir, sample_ids: torch.Tensor, tol: float = 1e-4, mean_tol: float = 1e-5) -> dict:
    """Compare our fp32 logits with the HF class loaded from `ckpt_dir` (stock classes; golfo_ultra loads its own
    exported remote code with trust_remote_code=True)."""
    from transformers import AutoModelForCausalLM
    device = next(model.parameters()).device
    trust = getattr(model, "hf_trust_remote_code", False)
    hf = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), trust_remote_code=trust, torch_dtype=torch.float32)
    hf = hf.to(device).eval()
    expected_type = "glm4_moe" if getattr(model, "is_moe", False) else getattr(model, "hf_model_type", None)
    expected_type = expected_type or model.cfg.arch
    assert hf.config.model_type == expected_type, (hf.config.model_type, expected_type)
    assert hf.dtype == torch.float32, hf.dtype
    # Stock XIELUActivation creates alpha_p/alpha_n in bf16 regardless of the load dtype; everything else is fp32.
    bad = [n for n, p in hf.named_parameters() if p.dtype != torch.float32 and ".act_fn." not in n]
    assert not bad, f"non-fp32 HF parameters: {bad[:4]}"
    was_training = model.training
    model.eval()
    ids = sample_ids.to(device)
    with _fp32_exact(), torch.autocast(device.type, enabled=False):
        ours = model.logits(ids).float()
        theirs = hf(input_ids=ids).logits.float()
    model.train(was_training)
    diff = (ours - theirs).abs()
    res = {"max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item(), "model_type": hf.config.model_type,
           "hf_params": sum(p.numel() for p in hf.parameters()), "shape": list(ids.shape)}
    if (res["max_abs_diff"] >= tol or res["mean_abs_diff"] >= mean_tol) and device.type == "cuda":
        # Late-training CUDA fp32 accumulation (fused qkv vs separate q/k/v or SDPA kernel) can exceed 1e-4;
        # verify exact IEEE fp32 parity on CPU before failing.
        res["cuda_max_abs_diff"], res["cuda_mean_abs_diff"] = res["max_abs_diff"], res["mean_abs_diff"]
        model_cpu = model.to("cpu").eval()
        hf_cpu = hf.to("cpu").eval()
        ids_cpu = sample_ids.to("cpu")
        ours_c = model_cpu.logits(ids_cpu).float()
        theirs_c = hf_cpu(input_ids=ids_cpu).logits.float()
        model.to(device).train(was_training)
        diff_c = (ours_c - theirs_c).abs()
        res["max_abs_diff"] = diff_c.max().item()
        res["mean_abs_diff"] = diff_c.mean().item()
        res["verified_on"] = "cpu_fp32_fallback"
        del hf_cpu
    assert res["max_abs_diff"] < tol and res["mean_abs_diff"] < mean_tol, f"HF parity failed: {res}"
    del hf
    return res
