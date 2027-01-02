"""Dump a fingerprint of one code tree: logits, loss, grads, optimizer param split. Run once per tree, then compare.
Usage: python equiv_test.py CODE_DIR PRESET OVERRIDE_JSON OUT.pt"""
import sys, json, torch
code, preset, ov, out = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
sys.path.insert(0, code)
import os; torch.set_num_threads(int(os.environ.get("EQV_THREADS", "8")))
from modeling_gen27 import make_preset_config, Gen27ForCausalLM
import optim_gen27 as og
cfg = make_preset_config(preset)
for k, v in ov.items():
    setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
torch.manual_seed(0)
net = Gen27ForCausalLM(cfg)
g = torch.Generator().manual_seed(1)
ids = torch.randint(2, 16384, (2, 96), generator=g)
ids[0, 40] = cfg.eos_token_id if hasattr(cfg, "eos_token_id") and cfg.eos_token_id is not None else 2
out_ = net(input_ids=ids, labels=ids)
out_.loss.backward()
grads = {n: p.grad.detach().float().norm().item() for n, p in net.named_parameters() if p.grad is not None}
res = og._split_matrix_and_adam_params(net, 0.008, 0.008, 0.0016, 0.006, 0.0, 0.0, 0.02, separate_sparse_pairs=True)
pid = {id(p): n for n, p in net.named_parameters()}
def sig(x):
    if isinstance(x, torch.nn.Parameter): return pid.get(id(x), "?")
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], torch.nn.Parameter): return x[0]
    if isinstance(x, dict): return {str(k): sig(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        v = [sig(i) for i in x]
        return sorted(v, key=str) if all(isinstance(i, str) for i in v) else v
    return x
split = sig(res)
torch.save({"logits": out_.logits.detach(), "loss": out_.loss.item(), "grads": grads,
            "params": {n: tuple(p.shape) for n, p in net.named_parameters()}, "split": split}, out)
print("dumped", code, preset, ov, "loss=%.6f" % out_.loss.item(), "nparams=%d" % sum(p.numel() for p in net.parameters()))
