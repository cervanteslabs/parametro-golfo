"""Generate and validate the two-file trust_remote_code package from an exported v8 run."""
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
MODEL = "modeling_golfo_ultra.py"
WEIGHTS = "model.safetensors"


def patched(source: str) -> str:
    """Fail closed on incompatible v8 changes. No runtime source transforms or external imports."""
    edits = [
        ("class GolfoUltraForCausalLM(GolfoUltraPreTrainedModel):", "class _V8ForCausalLM(GolfoUltraPreTrainedModel):"),
        ('GolfoUltraForCausalLM.register_for_auto_class("AutoModelForCausalLM")', ""),
        ("return (ids == eos_id).to(torch.int32).cumsum", "return (ids <= eos_id).to(torch.int32).cumsum"),
        ("def mixture_pieces(self, ids, attn_masks=None, router_w=None, return_zsrc: bool = False):",
         "def mixture_pieces(self, ids, attn_masks=None, router_w=None, return_zsrc=False, posthoc_hidden=False):"),
        ("extra = (zsrc,) if return_zsrc else ()", "extra = (hn,) if posthoc_hidden else ((zsrc,) if return_zsrc else ())"),
        ("            elif self.bias_in_logits:", """            elif ROUTE.get() != "normal":
                scores, idx, w = route_pick(logits, self.expert_bias, self.top_k, self.bias_in_logits, ROUTE.get())
            elif self.bias_in_logits:"""),
        ("    outs, start = [], 0", """    if xs.is_cuda and xs.dtype == torch.float32:
        return expert_tiles(xs, counts, w_up, w_down, align, act)
    outs, start = [], 0"""),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"unrecognized v8 source around {old}")
        source = source.replace(old, new)
    for name in ("ngram_memory.py", "phrase_memory.py", "bpe_pairs.py", "rutas_patch.py", "hf_wrapper.py.inc"):
        source += "\n\n" + (HERE / name).read_text().split("# BUILD")[0]
    compile(source, MODEL, "exec")
    return source


def stage(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("configuration_golfo_ultra.py", "config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(src / name, dst / name)
    (dst / MODEL).write_text(patched((src / MODEL).read_text()))


def load_v8(src: Path, dst: Path, device: str) -> torch.nn.Module:
    cfg = AutoConfig.from_pretrained(dst, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    model.load_state_dict(load_file(src / WEIGHTS), strict=True, assign=True)
    return model.eval().to(device)


@torch.no_grad()
def interpolate(model: torch.nn.Module, earlier: Path, weight: float) -> int:
    if not 0 <= weight <= 1:
        raise ValueError("invalid interpolation weight")
    n = 0
    with safe_open(earlier / WEIGHTS, framework="pt", device="cpu") as f:
        for name, param in model.named_parameters():
            if param.is_floating_point() and param.requires_grad:
                old = f.get_tensor(name).to(param)
                if old.shape != param.shape:
                    raise ValueError(name)
                param.copy_((1 - weight) * param + weight * old)
                n += param.numel()
    return n


@torch.no_grad()
def certify(model: torch.nn.Module, ids: torch.Tensor) -> tuple:
    x = ids[:1, :64].clone()
    x[:, 30] = 1
    ref = model(x).logits
    future = x.clone()
    future[:, 40] = (future[:, 40] + 1) % model.config.vocab_size
    past = x.clone()
    past[:, :30] = 2 + (past[:, :30] + 19) % (model.config.vocab_size - 2)
    stats = {"future_diff": (model(future).logits[:, :40] - ref[:, :40]).abs().max().item(),
             "eos_diff": (model(past).logits[:, 30:] - ref[:, 30:]).abs().max().item(),
             "normalization": max(lp.logsumexp(-1).abs().max().item()
                                  for lp in (ref, model(x[:, :1]).logits, model(x[:, :2]).logits))}
    if not (stats["future_diff"] == stats["eos_diff"] == 0 and stats["normalization"] < 1e-5):
        raise ValueError(stats)
    return stats, x, ref


@torch.no_grad()
def export(model: torch.nn.Module, dst: Path, probe: torch.Tensor) -> dict:
    cfg = json.loads((dst / "config.json").read_text())
    cfg.update({k: v for k, v in vars(model.config).items() if k.startswith("posthoc_")})
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, dst / WEIGHTS, metadata={"format": "pt"})
    stats, x, ref = certify(model, probe)
    if x.is_cuda and model.ng_ck3.is_cuda:
        model.config.posthoc_table_device = "cpu"
        model.to(x.device)
        stats["cpu_table_diff"] = (model(x).logits - ref).abs().max().item()
        if not stats["cpu_table_diff"] < 1e-6:
            raise ValueError(stats)
        model.config.posthoc_table_device = cfg["posthoc_table_device"]
        model.to(x.device)
    other, loading = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True, output_loading_info=True)
    if any(loading.values()):
        raise RuntimeError(loading)
    other.eval().to(x.device)
    stats["reload_diff"] = (other(x).logits - ref).abs().max().item()
    if not stats["reload_diff"] <= 1e-5:
        raise ValueError(stats)
    stats.update(safetensors_elements=sum(t.numel() for t in state.values()),
                 safetensors_bytes=(dst / WEIGHTS).stat().st_size,
                 parameters=sum(p.numel() for p in model.parameters()))
    return stats
