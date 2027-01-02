# Iberia Marea, 2026. Adaptación de Neorichi e Iznardo, Apache-2.0. Véase NOTICE.
"""Synthetic controls inherited from Alberti v4 and the Marea budget test."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_w7 import MINIGOLFO_CAP, audit_flops_w7
from modeling_marea import IberiaMareaConfig, IberiaMareaForCausalLM, build_tokenizer_tables, make_w7_config
from optim_w7 import NorMuonW7Optim


def _make_synthetic_vocab(v: int = 256) -> dict[str, int]:
    vocab = {"<bos>": 0, "<eos>": 1}
    base_words = ["hola", "Hola", "casa", "casas", "niño", "Niño", "árbol", "Árbol", "es", "en", "de", "la", "el", "ción", "mente"]
    for i in range(2, v):
        w = base_words[(i - 2) % len(base_words)]
        vocab[f"{w}{i}"] = i
    return vocab


def _randomize_zero_init_gates(net: IberiaMareaForCausalLM):
    """Non-zero randomize all zero-initialized gates/scales so EVERY branch is actively exercised in causality tests!"""
    torch.manual_seed(777)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.abs().max().item() < 1e-6:
                p.normal_(0.0, 0.25)


def check_pr149_and_integrity(name: str, value_embeds: int, use_ademamix: bool):
    print(f"\n=== Integrity + PR #149 Audit: {name} (VE={value_embeds}, AdEMAMix={use_ademamix}) ===", flush=True)
    vocab = _make_synthetic_vocab(256)
    tables = build_tokenizer_tables(vocab)
    cfg = IberiaMareaConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        attn_dim=96,
        head_dim=32,
        num_kv_heads=1,
        moe_experts=8,
        moe_topk=2,
        moe_expert_dim=64,
        moe_shared_dim=128,
        readout_layers=(1, 2),
        backout_layer=2,
        value_embeds=value_embeds,
        lex_tables=10,
        lex_buckets=512,
        lex_dim=16,
        lex_ple_rank=16,
        engram_layers=(1, 2),
        engram_post=True,
        engram_tables=6,
        engram_buckets=256,
        engram_dim=8,
        morph_dim=16,
        morph_vocab_size=int(tables["morph_vocab_size"]),
        morph_nnz=int(tables["morph_nnz"]),
        mos_rank=16,
        delta_dim=32,
        delta_heads=2,
        pointer_dim=32,
        pointer_heads=4,
        max_position_embeddings=64,
    )
    torch.manual_seed(42)
    net = IberiaMareaForCausalLM(cfg)
    net.load_tokenizer_tables(tables)
    _randomize_zero_init_gates(net)
    net.eval()

    # 1) Future causality (< 1e-5)
    seq_a = torch.randint(2, 256, (2, 32))
    seq_b = seq_a.clone()
    seq_b[:, 18:] = torch.randint(2, 256, (2, 14))
    with torch.no_grad():
        la = net(seq_a).logits
        lb = net(seq_b).logits
    fut_diff = (la[:, :18] - lb[:, :18]).abs().max().item()
    assert fut_diff < 1e-5, f"Future leak: {fut_diff}"
    print(f"  [PASS] Future causality max diff: {fut_diff:.2e}", flush=True)

    # 2) <eos> document boundary isolation (< 1e-5)
    eos = cfg.eos_token_id
    doc_a = torch.randint(2, 256, (2, 32))
    doc_a[:, 14] = eos
    doc_b = doc_a.clone()
    doc_b[:, :14] = torch.randint(2, 256, (2, 14))
    with torch.no_grad():
        da = net(doc_a).logits
        db = net(doc_b).logits
    eos_diff = (da[:, 14:] - db[:, 14:]).abs().max().item()
    assert eos_diff < 1e-5, f"EOS leak: {eos_diff}"
    print(f"  [PASS] <eos> isolation max diff:  {eos_diff:.2e}", flush=True)

    # 3) Adversarial repeated-pattern across <eos> (triggers ROSA, delta, pointer, suffixes, Engram!)
    pat = torch.tensor([10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20], dtype=torch.long)
    adv_a = torch.cat([pat, torch.tensor([eos]), pat, torch.tensor([60, 70, 80, 90, 10, 20, 30])]).unsqueeze(0)
    adv_b = adv_a.clone()
    adv_b[0, :12] = torch.tensor([99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88])
    with torch.no_grad():
        aa = net(adv_a).logits
        ab = net(adv_b).logits
    adv_diff = (aa[:, 12:] - ab[:, 12:]).abs().max().item()
    assert adv_diff < 1e-5, f"Adversarial <eos> leak: {adv_diff}"
    print(f"  [PASS] Adversarial <eos> diff:    {adv_diff:.2e}", flush=True)

    # 4) PR #149 Batch-row independence (< 1e-5)
    batch_in = torch.randint(2, 256, (4, 32))
    with torch.no_grad():
        out_b4 = net(batch_in).logits
        out_b1 = net(batch_in[:1]).logits
    batch_diff = (out_b4[:1] - out_b1).abs().max().item()
    assert batch_diff < 1e-5, f"PR #149 batch-row drift: {batch_diff}"
    print(f"  [PASS] PR #149 batch indep diff:  {batch_diff:.2e}", flush=True)

    # 5) PR #149 logsumexp_err < 1e-5
    lse_err = out_b4.logsumexp(dim=-1).abs().max().item()
    assert lse_err < 1e-5, f"PR #149 logsumexp_err: {lse_err}"
    print(f"  [PASS] PR #149 logsumexp_err:     {lse_err:.2e}", flush=True)

    # 6) objective() == forward() exact NLL equivalence (< 1e-5)
    y_tg = torch.randint(2, 256, (2, 32))
    with torch.no_grad():
        _, tok_nll, _ = net.objective(seq_a, y_tg, use_grouped_mm=False)
        lp_fwd = net(seq_a).logits
        nll_fwd = -lp_fwd.gather(-1, y_tg.unsqueeze(-1)).squeeze(-1)
    nll_diff = (tok_nll - nll_fwd).abs().max().item()
    assert nll_diff < 1e-5, f"objective vs forward NLL diff: {nll_diff}"
    print(f"  [PASS] objective==forward diff:   {nll_diff:.2e}", flush=True)

    # 7) HF save_pretrained + trust_remote_code reload (< 1e-6)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        net.save_pretrained(td_p, safe_serialization=True)
        (td_p / "modeling_marea.py").write_text((SCRIPT_DIR / "modeling_marea.py").read_text(encoding="utf-8"), encoding="utf-8")
        cfg_f = td_p / "config.json"
        cdict = json.loads(cfg_f.read_text(encoding="utf-8"))
        cdict["auto_map"] = {
            "AutoConfig": "modeling_marea.IberiaMareaConfig",
            "AutoModelForCausalLM": "modeling_marea.IberiaMareaForCausalLM",
        }
        cfg_f.write_text(json.dumps(cdict, indent=2) + "\n", encoding="utf-8")
        reloaded = AutoModelForCausalLM.from_pretrained(td_p, trust_remote_code=True).eval()
        with torch.no_grad():
            lr = reloaded(seq_a).logits
        rel_diff = (la - lr).abs().max().item()
        assert rel_diff < 1e-6, f"HF reload diff: {rel_diff}"
    print(f"  [PASS] HF save/reload max diff:   {rel_diff:.2e}", flush=True)

    # 8) 3 finite training steps + dropout tensors + router bias update
    net.train()
    opt = NorMuonW7Optim(net, batch=4, use_ademamix=use_ademamix)
    for step_i in range(3):
        net.zero_grad(set_to_none=True)
        ids = torch.randint(2, 256, (2, 32))
        y = torch.randint(2, 256, (2, 32))
        rw = torch.tensor([0.8, 1.2])
        loss, _, b_loads = net.objective(
            ids,
            y,
            row_weights=rw,
            router_row_weights=rw,
            z_loss_scale=torch.tensor(0.9),
            lex_drop=torch.tensor(0.10),
            engram_drop=torch.tensor(0.10),
            resid_drop=torch.tensor(0.03),
            routed_drop=torch.tensor(0.04),
            use_grouped_mm=False,
        )
        assert torch.isfinite(loss), f"Non-finite loss at step {step_i}: {loss}"
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(step_i, 10)
        net.apply_router_bias_update(b_loads, 0.005)
    print(f"  [PASS] 3 train steps finite (last loss={loss.item():.4f}, grad={grad_norm.item():.4f})", flush=True)


def check_full_scale_flops(tok_path: Path):
    print("\n=== Marea FLOPs audit (use_grouped_mm=False) ===", flush=True)
    if tok_path is not None and tok_path.is_file():
        vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
        tables = build_tokenizer_tables(vocab)
        m_vocab = int(tables["morph_vocab_size"])
        m_nnz = int(tables["morph_nnz"])
        print(f"  Loaded official tokenizer tables: morph_vocab={m_vocab}, morph_nnz={m_nnz}", flush=True)
    else:
        tables = None
        m_vocab, m_nnz = 21000, 285000
        print(f"  Using default morph dims: morph_vocab={m_vocab}, morph_nnz={m_nnz}", flush=True)

    specs = [("alberti_v4_b_moe128g", 64, 8, 10_960, True)]
    for preset, batch, micro, steps, use_amix in specs:
        cfg = make_w7_config(preset, morph_vocab_size=m_vocab, morph_nnz=m_nnz)
        cfg.marea = True
        net = IberiaMareaForCausalLM(cfg)
        if tables is not None:
            net.load_tokenizer_tables(tables)
        opt = NorMuonW7Optim(net, batch=batch, use_ademamix=use_amix, expert_ns_iters=5)
        res = audit_flops_w7(net, opt, batch=batch, micro=micro, steps=steps, seq_len=1000, device="cpu", use_ema=True)
        p = res["parametros"]
        print(json.dumps(res), flush=True)
        bd = res["breakdown"]
        print(
            f"\n  [{preset}] tokens={res['tokens']/1e6:.1f}M | B={batch} (micro={micro}) x {steps} steps | "
            f"N_tot={p['totales']/1e6:.2f}M | N_act={p['activos']/1e6:.2f}M\n"
            f"    6*N_act*D      = {res['flops_6nd_active']/1e15:.2f} PF\n"
            f"    Extended causal= {res['flops_extended_causal']/1e15:.2f} PF "
            f"(model+attn={bd['model_and_attn']/1e15:.2f}, morph_fixed/micro={bd['micro_fixed_morph']/1e9:.2f}GF, "
            f"canon={bd['canon_6n']/1e15:.2f}, rosa={bd['rosa_reserve']/1e15:.2f}, "
            f"opt={bd['optimizer']/1e15:.2f}, ema={bd['ema']/1e15:.2f}, idx={bd['hash_indices']/1e15:.2f})\n"
            f"    REPORTED       = {res['flops_reported']/1e15:.2f} PF | margin={res['margin_pct']:+.2f}% | "
            f"within_cap={res['within_minigolfo_cap']}",
            flush=True,
        )
        assert res["within_minigolfo_cap"], f"{preset} exceeded 3e17 FLOPs cap!"


def main():
    check_pr149_and_integrity("alberti_v4_a (Arm A)", value_embeds=0, use_ademamix=False)
    check_pr149_and_integrity("alberti_v4_b (Arm B)", value_embeds=2, use_ademamix=True)
    tok_p = Path("tokenizer/spanislm-16k-baseline/tokenizer.json")
    if "--budget" in sys.argv:
        check_full_scale_flops(tok_p)
    print("\nControls passed", flush=True)


if __name__ == "__main__":
    main()
