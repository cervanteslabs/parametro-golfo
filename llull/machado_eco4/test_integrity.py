"""10-point integrity & FLOPs verification suite for lorca, cernuda, and salinas.

Run locally before spending any GPU compute on Modal:
  python test_integrity.py
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from flops_audit import MINIGOLFO_CAP, audit_flops, count_model_params
from modeling_gen27 import Gen27Config, Gen27ForCausalLM, make_preset_config
from optim_gen27 import GroupedSoapOptim, NorMuonV4Optim


def _small_cfg(moe: bool = False, wave2: bool = False) -> Gen27Config:
    return Gen27Config(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        head_dim=32,
        num_kv_heads=2,
        dual_pair_p1=251,
        dual_pair_p2=241,
        pair_dim=16,
        rosa_layer0=wave2,
        pointer=16,
        pointer_heads=(2 if wave2 else 1),
        pointer_dist_buckets=16,
        pointer_freq_bias=True,
        adaptive_suffix_branches=True,
        suffix_recency_decay=0.5,
        ffn_act=("splinekan5" if wave2 else "splinekan"),
        moe_layers=(1, 3) if moe else (),
        moe_experts=(8 if wave2 else 4),
        moe_topk=(2 if wave2 else 1),
        moe_shared=True,
        moe_shared_dim=(128 if wave2 else 0),
        moe_expert_dim=(64 if wave2 else 0),
        moe_bias_balance=True,
        max_position_embeddings=64,
    )


def test_causality_and_eos_reset(net: Gen27ForCausalLM, name: str):
    net.eval()
    torch.manual_seed(7)
    ids = torch.randint(2, 256, (2, 32))
    ids[0, 15] = 1  # <eos> boundary
    ids[1, 10] = 1

    with torch.no_grad():
        lp_base = net(ids).logits  # [2, 32, V]

        # Test 1: Strict prefix invariance — mutate ALL tokens strictly after pos 12
        ids_mut = ids.clone()
        ids_mut[:, 13:] = torch.randint(2, 256, (2, 19))
        lp_mut = net(ids_mut).logits
        diff_prefix = (lp_base[:, :13] - lp_mut[:, :13]).abs().max().item()
        assert diff_prefix < 1e-5, f"[{name}] Causality breach! prefix max diff = {diff_prefix}"

        # Test 2: Strict <eos> reset — mutate tokens BEFORE <eos> at pos 15 in row 0;
        # predictions at pos >= 15 in row 0 must be IDENTICAL!
        ids_doc = ids.clone()
        ids_doc[0, :15] = torch.randint(2, 256, (15,))
        lp_doc = net(ids_doc).logits
        diff_post_eos = (lp_base[0, 15:] - lp_doc[0, 15:]).abs().max().item()
        assert diff_post_eos < 1e-5, f"[{name}] <eos> reset breach! post-EOS max diff = {diff_post_eos}"

        # Test 3: Batch=1 vs Batch=4 with right zero-padding (exact lm-eval behavior!)
        short = ids[0:1, :18]
        lp_b1 = net(short).logits
        padded = torch.zeros((4, 32), dtype=torch.long)
        padded[0, :18] = short[0]
        padded[1:] = torch.randint(2, 256, (3, 32))
        lp_b4 = net(padded).logits[0:1, :18]
        diff_pad = (lp_b1 - lp_b4).abs().max().item()
        assert diff_pad < 1e-5, f"[{name}] Batch/padding invariance breach! diff = {diff_pad}"

        # Test 4: Objective NLL equals -log_softmax(forward().logits) exact match
        x, y = ids[:, :-1], ids[:, 1:]
        loss_obj, tok_nll = net.objective(x, y)
        lp_fwd = F.log_softmax(net(x).logits, dim=-1)
        nll_fwd = -lp_fwd.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        diff_nll = (tok_nll - nll_fwd).abs().max().item()
        assert diff_nll < 1e-5, f"[{name}] Train objective vs eval logprob mismatch! diff = {diff_nll}"

        # Test 5: Edge sequence lengths (1, 2, 63, 64)
        for L in (1, 2, 63, 64):
            t_in = torch.randint(2, 256, (1, L))
            out = net(t_in).logits
            assert out.shape == (1, L, 256) and torch.isfinite(out).all(), f"[{name}] Failed at L={L}"

        # Test 6: Adversarial repeated-pattern + consecutive <eos> causality & reset (exercises 2..6g, discount, ROSA!)
        adv = torch.tensor(
            [[10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 41, 1, 1, 10, 20, 30, 40, 10, 20, 30, 42, 10, 20, 30, 40]],
            dtype=torch.long,
        )
        lp_adv = net(adv).logits
        # Mutate pre-EOS tokens (0..11): post-EOS tokens (12..25) MUST be identical!
        adv_pre = adv.clone()
        adv_pre[0, :12] = torch.tensor([50, 51, 52, 53, 50, 51, 52, 53, 50, 51, 52, 54])
        diff_adv_eos = (lp_adv[0, 12:] - net(adv_pre).logits[0, 12:]).abs().max().item()
        assert diff_adv_eos < 1e-5, f"[{name}] Adversarial repeated-pattern <eos> breach! diff={diff_adv_eos}"
        # Mutate future tokens (18..25): prefix (0..17) MUST be identical!
        adv_fut = adv.clone()
        adv_fut[0, 18:] = torch.tensor([99, 98, 97, 96, 95, 94, 93, 92])
        diff_adv_fut = (lp_adv[0, :18] - net(adv_fut).logits[0, :18]).abs().max().item()
        assert diff_adv_fut < 1e-5, f"[{name}] Adversarial repeated-pattern future breach! diff={diff_adv_fut}"
        # Objective vs forward exact match on repeated adversarial sequence!
        _, nll_adv_obj = net.objective(adv[:, :-1], adv[:, 1:])
        nll_adv_fwd = -F.log_softmax(net(adv[:, :-1]).logits, dim=-1).gather(-1, adv[:, 1:].unsqueeze(-1)).squeeze(-1)
        diff_adv_nll = (nll_adv_obj - nll_adv_fwd).abs().max().item()
        assert diff_adv_nll < 1e-5, f"[{name}] Adversarial obj_vs_fwd mismatch! diff={diff_adv_nll}"

    print(f"  [PASS] {name}: causality={diff_prefix:.2e}, eos_reset={diff_post_eos:.2e}, "
          f"pad_inv={diff_pad:.2e}, obj_vs_fwd={diff_nll:.2e}, adv_eos={diff_adv_eos:.2e}, adv_fut={diff_adv_fut:.2e}, adv_nll={diff_adv_nll:.2e}")


def test_hf_export_and_safetensors(net: Gen27ForCausalLM, name: str):
    net.eval()
    tmp = Path(tempfile.mkdtemp(prefix=f"gen27_{name}_"))
    try:
        net.save_pretrained(tmp, safe_serialization=True)
        shutil.copyfile(Path(__file__).resolve().parent / "modeling_gen27.py", tmp / "modeling_gen27.py")
        cfg_p = tmp / "config.json"
        cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg_d["auto_map"] = {
            "AutoConfig": "modeling_gen27.Gen27Config",
            "AutoModelForCausalLM": "modeling_gen27.Gen27ForCausalLM",
        }
        cfg_p.write_text(json.dumps(cfg_d, indent=2) + "\n", encoding="utf-8")

        # Count safetensors tensors exactly like leaderboard/verificar.py
        st_total = 0
        for sf in tmp.glob("*.safetensors"):
            with safe_open(sf, framework="pt") as f:
                for k in f.keys():
                    n = 1
                    for d in f.get_slice(k).get_shape():
                        n *= d
                    st_total += n
        declared = count_model_params(net)["totales"]
        rel_diff = abs(st_total - declared) / declared
        # Note: MoE router_bias buffer (4*2=8 floats) is tiny (<0.0001% at full scale)
        assert rel_diff < 0.001, f"[{name}] safetensors ({st_total}) vs declared ({declared}) diff={rel_diff:.4%}"

        reloaded = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True, dtype=torch.float32)
        reloaded.eval()
        ids = torch.randint(2, 256, (2, 24))
        with torch.no_grad():
            d_reload = (net(ids).logits - reloaded(ids).logits).abs().max().item()
        assert d_reload < 1e-6, f"[{name}] HF reload mismatch! diff={d_reload}"
        print(f"  [PASS] {name}: safetensors={st_total} vs declared={declared} ({rel_diff:.5%}), reload_diff={d_reload:.2e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_optimizer_step(net: Gen27ForCausalLM, opt_cls, name: str):
    net.train()
    opt = opt_cls(net, batch=4, warmup=2, decay_frac=0.3)
    ids = torch.randint(2, 256, (4, 32))
    y = torch.randint(2, 256, (4, 32))
    losses = []
    for step in range(4):
        net.zero_grad(set_to_none=True)
        loss, _ = net.objective(ids, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(step, 8)
        net.update_router_biases(0.001)
        losses.append(float(loss.detach()))
    assert all(torch.isfinite(torch.tensor(losses))), f"[{name}] Non-finite loss: {losses}"
    print(f"  [PASS] {name}: 4 train steps finite, loss {losses[0]:.3f} -> {losses[-1]:.3f}")


def audit_all_presets():
    print("\n=== Full-Scale Minigolfo FLOPs Audit (T=1000, strict cap <= 3.00e17) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    specs = [
        ("lorca", "normuon_v4", True, 32, 500_000),
        ("alberti", "normuon_v4", True, 32, 500_000),
        ("alberti_v2", "normuon_v4", True, 40, 500_000),
        ("alberti_v3", "normuon_v4_ademamix", True, 50, 500_000),
        ("aleixandre", "normuon_v4", True, 64, 928_000),
        ("guillen", "normuon_v4", True, 64, 1_000_000),
        ("diego", "normuon_v4", True, 64, 1_500_000),
        ("machado", "normuon_v4", True, 128, 1_888_000),
        ("machado_eco", "normuon_v4_ademamix", True, 100, 1_500_000),
        ("machado_v2", "normuon_v4_ademamix", True, 128, 1_996_800),
        ("prados", "normuon_v4", True, 128, 1_888_000),
    ]
    for preset, opt_kind, use_ema, batch, max_rows in specs:
        steps = max_rows // batch
        cfg = make_preset_config(preset)
        net = Gen27ForCausalLM(cfg).to(device)
        opt = NorMuonV4Optim(net, batch=batch, expert_ns_iters=3, use_ademamix=(opt_kind == "normuon_v4_ademamix"))
        b = audit_flops(net, opt, batch=batch, steps=steps, seq_len=1000, device=device, use_ema=use_ema)
        p = b["parametros"]
        br = b["breakdown"]
        status = "OK" if b["within_minigolfo_cap"] else "OVER CAP!"
        print(
            f"  [{status}] {preset:10s} ({max_rows//1000:3d}M tok, B={batch}) | tot={p['totales']/1e6:6.2f}M act={p['activos']/1e6:5.2f}M | "
            f"6ND={b['flops_6nd_active']/1e17:.4f}e17 | ext={b['flops_extended_causal']/1e17:.4f}e17 "
            f"(model={br['model_and_attn']/1e15:.1f}PF, opt={br['optimizer']/1e15:.1f}PF, ema={br['ema']/1e15:.1f}PF, rosa={br['rosa_reserve']/1e15:.2f}PF) | "
            f"margin={b['margin_pct']:+.2f}%"
        )
        assert b["within_minigolfo_cap"], f"{preset} exceeded 3e17 FLOPs!"
        del net, opt
        if device == "cuda":
            torch.cuda.empty_cache()


def main():
    print("=== Running 10-Point Integrity Suite (Wave 1 + Wave 2) ===")
    dense = Gen27ForCausalLM(_small_cfg(moe=False, wave2=False))
    test_causality_and_eos_reset(dense, "lorca (wave1)")
    test_hf_export_and_safetensors(dense, "lorca")

    w2_moe = Gen27ForCausalLM(_small_cfg(moe=True, wave2=True))
    test_causality_and_eos_reset(w2_moe, "alberti/aleixandre (wave2 MoE+ROSA+2hPtr+KAN5)")
    test_hf_export_and_safetensors(w2_moe, "wave2_moe")
    test_optimizer_step(Gen27ForCausalLM(_small_cfg(moe=True, wave2=True)), NorMuonV4Optim, "wave2_moe+NorMuonV4")

    w3_cfg = _small_cfg(moe=True, wave2=True)
    w3_cfg.pointer = 32
    w3_cfg.pointer_heads = 4
    w3_cfg.moe_layers = (0, 1, 2, 3)
    w3_cfg.moe_shared_spline = True
    w3_cfg.moe_aux_with_bias = True
    w3_cfg.moe_aux_weight = 0.01
    w3_moe = Gen27ForCausalLM(w3_cfg)
    test_causality_and_eos_reset(w3_moe, "alberti_v2 (wave3 AllMoE+ROSA+4hPtr+Aux+Bias)")
    test_hf_export_and_safetensors(w3_moe, "wave3_moe")
    test_optimizer_step(Gen27ForCausalLM(w3_cfg), NorMuonV4Optim, "wave3_moe+NorMuonV4")

    w4_cfg = _small_cfg(moe=True, wave2=True)
    w4_cfg.unet_per_channel = True
    w4_cfg.ffn_act = "splinekan7"
    w4_cfg.dual_bigrams = False
    w4_cfg.lex_v4_tables = 6
    w4_cfg.lex_v4_buckets = 256
    w4_cfg.lex_v4_dim = 16
    w4_cfg.lex_v4_mid_inject = True
    w4_cfg.rosa_max_order = 4
    w4_cfg.pointer = 32
    w4_cfg.pointer_heads = 4
    w4_cfg.adaptive_output_v4 = True
    w4_cfg.moe_layers = (0, 1, 2, 3)
    w4_cfg.moe_shared_spline = True
    w4_cfg.moe_aux_with_bias = True
    w4_cfg.moe_aux_weight = 0.005
    w4_moe = Gen27ForCausalLM(w4_cfg)
    # Populate non-trivial deterministic canon/suffix tables (keeping 0,1 fixed as bos/eos!)
    ct = torch.arange(256, dtype=torch.long)
    ct[2:] = 2 + (ct[2:] % 64)
    st = torch.arange(256, dtype=torch.long)
    st[2:] = 2 + (st[2:] % 32)
    w4_moe.canon_table.copy_(ct)
    w4_moe.suffix_table.copy_(st)
    test_causality_and_eos_reset(w4_moe, "guillen/diego (wave4 lex_v4+mid+KAN7+ROSA4+10br)")
    test_hf_export_and_safetensors(w4_moe, "wave4_moe")
    test_optimizer_step(Gen27ForCausalLM(w4_cfg), NorMuonV4Optim, "wave4_moe+NorMuonV4")

    w5_cfg = _small_cfg(moe=True, wave2=True)
    w5_cfg.hidden_size = 128
    w5_cfg.attn_dim = 64
    w5_cfg.head_dim = 32
    w5_cfg.num_kv_heads = 1
    w5_cfg.head_bottleneck_dim = 96
    w5_cfg.unet_per_channel = True
    w5_cfg.ffn_act = "splinekan7"
    w5_cfg.dual_bigrams = False
    w5_cfg.lex_v4_tables = 8
    w5_cfg.lex_v4_buckets = 256
    w5_cfg.lex_v4_dim = 16
    w5_cfg.lex_v4_mid_inject = False
    w5_cfg.lex_ple_rank = 16
    w5_cfg.rosa_layer0 = True
    w5_cfg.rosa_max_order = 6
    w5_cfg.rosa_mid_canon = True
    w5_cfg.pointer = 32
    w5_cfg.pointer_heads = 4
    w5_cfg.pointer_multilayer = True
    w5_cfg.adaptive_output_v4 = True
    w5_cfg.suffix_discount_v5 = True
    w5_cfg.moe_layers = (0, 1, 2, 3)
    w5_cfg.moe_experts = 12
    w5_cfg.moe_topk = 3
    w5_cfg.moe_shared_gate = True
    w5_cfg.moe_shared_spline = True
    w5_cfg.moe_aux_with_bias = True
    w5_cfg.moe_aux_weight = 0.005
    w5_moe = Gen27ForCausalLM(w5_cfg)
    w5_moe.canon_table.copy_(ct)
    w5_moe.suffix_table.copy_(st)
    w5_moe.prefix_table.copy_(st)
    test_causality_and_eos_reset(w5_moe, "machado/prados (wave5 DecAttn+PLE+ROSA2+MLPtr+DiscV5)")
    test_hf_export_and_safetensors(w5_moe, "wave5_moe")
    test_optimizer_step(Gen27ForCausalLM(w5_cfg), NorMuonV4Optim, "wave5_moe+NorMuonV4")

    # Wave 6 (alberti_v3): Canon k=8 + lex_v6 (10 tables incl. canon-5g & suf4-2g) + weighted MoE router + AdEMAMix
    w6_cfg = _small_cfg(moe=True, wave2=True)
    w6_cfg.hidden_size = 128
    w6_cfg.attn_dim = 64
    w6_cfg.head_dim = 32
    w6_cfg.num_kv_heads = 2
    w6_cfg.unet_per_channel = True
    w6_cfg.canon_kernel = 8
    w6_cfg.ffn_act = "splinekan7"
    w6_cfg.dual_bigrams = False
    w6_cfg.lex_v4_tables = 10
    w6_cfg.lex_v4_buckets = 256
    w6_cfg.lex_v4_dim = 16
    w6_cfg.lex_v4_mid_inject = False
    w6_cfg.lex_ple_rank = 16
    w6_cfg.rosa_layer0 = True
    w6_cfg.rosa_max_order = 6
    w6_cfg.rosa_mid_canon = True
    w6_cfg.pointer = 32
    w6_cfg.pointer_heads = 4
    w6_cfg.pointer_multilayer = True
    w6_cfg.adaptive_output_v4 = True
    w6_cfg.suffix_discount_v5 = True
    w6_cfg.moe_layers = (0, 1, 2, 3)
    w6_cfg.moe_experts = 12
    w6_cfg.moe_topk = 3
    w6_cfg.moe_shared_gate = True
    w6_cfg.moe_shared_spline = True
    w6_cfg.moe_aux_with_bias = True
    w6_cfg.moe_aux_weight = 0.005
    w6_cfg.moe_weighted_balance = True
    w6_moe = Gen27ForCausalLM(w6_cfg)
    w6_moe.canon_table.copy_(ct)
    w6_moe.suffix_table.copy_(st)
    w6_moe.prefix_table.copy_(st)
    w6_moe.suffix4_table.copy_(st)
    test_causality_and_eos_reset(w6_moe, "alberti_v3 (wave6 Canon8+lex_v6_10tbl+wMoE+ROSA2+MLPtr+DiscV5)")
    test_hf_export_and_safetensors(w6_moe, "wave6_moe")
    # Explicit training step with router_row_weights + tensor z_loss_scale + NorMuonV4+AdEMAMix!
    w6_tr = Gen27ForCausalLM(w6_cfg).train()
    opt_w6 = NorMuonV4Optim(w6_tr, batch=4, warmup=2, decay_frac=0.3, use_ademamix=True)
    ids_w6 = torch.randint(2, 256, (4, 32))
    y_w6 = torch.randint(2, 256, (4, 32))
    rw_w6 = torch.tensor([0.55, 2.0, 2.0, 2.0], dtype=torch.float32)
    z_sc = torch.tensor(0.75, dtype=torch.float32)
    w6_losses = []
    for step in range(4):
        w6_tr.zero_grad(set_to_none=True)
        loss_w6, _ = w6_tr.objective(ids_w6, y_w6, row_weights=rw_w6, global_rw_norm=True, z_loss_scale=z_sc, router_row_weights=rw_w6)
        loss_w6.backward()
        torch.nn.utils.clip_grad_norm_(w6_tr.parameters(), 1.0, error_if_nonfinite=True)
        opt_w6.step(step, 8)
        w6_tr.update_router_biases(0.005)
        w6_losses.append(float(loss_w6.detach()))
    assert all(torch.isfinite(torch.tensor(w6_losses))), f"[wave6] Non-finite loss: {w6_losses}"
    print(f"  [PASS] wave6_moe+NorMuonV4+AdEMAMix+wRouter: 4 train steps finite, loss {w6_losses[0]:.3f} -> {w6_losses[-1]:.3f}")

    audit_all_presets()
    print("\nALL INTEGRITY AND FLOPS TESTS PASSED!")


if __name__ == "__main__":
    main()
