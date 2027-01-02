"""Tiny CPU checks of the dry-run E5-A module: routes 3-5 index order, dispatch vs explicit per-expert product,
exact causality through all layers, and off-switch identity for routes 0-2. Synthetic tokens only."""
import importlib.util, sys, math
from pathlib import Path
import torch
import torch.nn.functional as F


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


new = load(Path(sys.argv[1]), "e5cand")
old = load(Path(sys.argv[2]), "published")


def vocab(v=256):
    d = {"<bos>": 0, "<eos>": 1}
    w = ["hola", "Hola", "casa", "casas", "niño", "Niño", "árbol", "Árbol", "es", "en", "de", "la", "el", "ción", "mente"]
    for i in range(2, v):
        d[f"{w[(i-2) % len(w)]}{i}"] = i
    return d


def small(m, experts=16, topk=8):
    torch.manual_seed(130)
    t = m.build_tokenizer_tables(vocab(256))
    cfg = m.IberiaMareaConfig(vocab_size=256, hidden_size=64, num_hidden_layers=4, attn_dim=64, head_dim=16,
        num_kv_heads=2, moe_experts=experts, moe_topk=topk, moe_expert_dim=32, moe_shared_dim=64,
        readout_layers=(1, 2), backout_layer=2, value_embeds=2, lex_buckets=512, lex_dim=16, lex_ple_rank=16,
        engram_layers=(1, 2), engram_buckets=512, engram_dim=8, morph_dim=16, morph_vocab_size=t["morph_vocab_size"],
        morph_nnz=t["morph_nnz"], mos_rank=16, delta_dim=32, pointer_dim=32, max_position_embeddings=128,
        marea=True, memory_rows=0, paired_residual=True, memory_groups=0, memory_values=0)
    net = m.IberiaMareaForCausalLM(cfg)
    net.load_tokenizer_tables(t)
    with torch.no_grad():
        for p in (net.memory.out.weight, net.router_out.weight, net.rosa_scale, net.rosa_mid_scale,
                  net.delta_readout.o_proj.weight):
            p.normal_(0, .09)
        for l in net.layers:
            l.router_bias.normal_(0, .3)  # exercise the biased selection
    return net.eval()


ok = True
# 1) index order
for k in (6, 8):
    s = torch.randn(64, 20)
    rank = s.argsort(descending=True)
    srt = s.gather(-1, rank)
    swap = (srt[:, k-1] - srt[:, k]) < 0.5
    exp3 = torch.cat((rank[:, :k-1], torch.where(swap, rank[:, k], rank[:, k-1])[:, None]), -1)
    exps = {0: rank[:, :k], 1: torch.cat((rank[:, :k-1], rank[:, k:k+1]), -1), 2: rank[:, :k+1],
            3: exp3, 4: rank[:, :k+2], 5: rank[:, :k-1]}
    for r, e in exps.items():
        ok &= torch.equal(new.route_indices(s, k, r), e)
print("index order ok", ok)

net = small(new)
ref = small(old)
ref.load_state_dict(net.state_dict(), strict=True)
# 2) dispatch vs explicit per-expert reference, 34 tokens crossing 64-row tiles
with torch.inference_mode():
    layer = net.layers[0]
    x = torch.randn(2, 17, layer.d)
    z = x.flatten(0, 1)
    raw = layer.router(z)
    sel = raw + layer.router_bias
    for r in range(6):
        ids = new.route_indices(sel, layer.moe_topk, r)
        mask = torch.zeros_like(raw).scatter(-1, ids, 1.0)
        w = raw.sigmoid() * mask
        w = w / w.sum(-1, keepdim=True)
        y = torch.zeros_like(z)
        for e in range(layer.moe_experts):
            mid = new.apply_spline_kan7(F.linear(z, layer.w_up[e]), layer.moe_spline_coeff)
            y += w[:, e:e+1] * F.linear(mid, layer.w_down[e])
        out, _, load_ = layer._route_moe(x, None, False, route=r)
        err = (y.view_as(x) - out).abs().max().item()
        good = torch.allclose(y.view_as(x), out, rtol=2e-5, atol=1e-6) and torch.equal(load_, mask.sum(0))
        ok &= good
        print(f"route {r}: experts/token {int(mask.sum(1)[0])}, max err {err:.2e}, ok {good}")
# 3) exact causality through all layers, and identity of routes 0-2 against the published module
with torch.inference_mode():
    x = torch.randint(2, 256, (2, 56))
    x[:, 0] = 1
    x[:, 30] = 1
    ch = x.clone()
    ch[:, 40:] = 7
    for r in range(6):
        a = net.distributions(x, use_grouped_mm=False, route=r)[0]
        b = net.distributions(ch, use_grouped_mm=False, route=r)[0]
        c = torch.equal(a[:, :40], b[:, :40])
        ok &= c
        msg = f"route {r}: causal exact {c}"
        if r < 3:
            p = ref.distributions(x, use_grouped_mm=False, route=r)[0]
            same = torch.equal(a, p)
            ok &= same
            msg += f", identical to published {same}"
        print(msg)


# 4) mixture: six weights in probability vs direct sum, and default = published weights
class Cfg:
    pass


c = Cfg()
print("default", new._e5_rutas(c))
c.e5_rutas = [[0, 0.5], [1, 0.1], [3, 0.1], [2, 0.1], [4, 0.1], [5, 0.1]]
R = new._e5_rutas(c)
lp = torch.randn(6, 3, 11).log_softmax(-1)
tot = None
for r, wgt in R:
    cur = lp[r] + math.log(wgt)
    tot = cur if tot is None else torch.logaddexp(tot, cur)
direct = sum(wgt * lp[r].double().exp() for r, wgt in R).log().float()
mix_ok = torch.allclose(tot, direct, atol=1e-6) and tot.logsumexp(-1).abs().max() < 1e-6
ok &= bool(mix_ok)
print("mixture ok", bool(mix_ok))
print("ALL_OK", bool(ok))
