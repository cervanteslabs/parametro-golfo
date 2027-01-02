"""Port PR 124 Engram (hsilvosa, sub1_golfo/v8/modeling_v8.py EngramV8Module) into machado Gen27.
Usage: python patch_engram.py /workspace/ours2/experimentos/machado
"""
import sys

d = sys.argv[1]


def sub(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) == count, (path, old[:80], s.count(old))
    s = s.replace(old, new)
    open(path, "w").write(s)


M = f"{d}/modeling_gen27.py"
if "class EngramG27" in open(M).read():
    print("already patched")
    raise SystemExit(0)

# ---- config fields
sub(M,
    "        moe_aux_weight: float = 0.001,\n",
    "        moe_aux_weight: float = 0.001,\n"
    "        # Engram (PR #124 port): per-depth hashed n-gram memory with context gating + causal conv\n"
    "        engram_layers: tuple[int, ...] = (),\n"
    "        engram_dim: int = 24,\n"
    "        engram_buckets_2g: int = 65521,\n"
    "        engram_buckets_3g: int = 131071,\n"
    "        engram_buckets_4g: int = 131063,\n"
    "        engram_buckets_skip: int = 65519,\n"
    "        engram_raw_2g: int = 65521,\n"
    "        engram_raw_3g: int = 131059,\n"
    "        engram_conv_kernel: int = 4,\n")
sub(M,
    "        self.lex_v4_tables = lex_v4_tables\n",
    "        self.lex_v4_tables = lex_v4_tables\n"
    "        self.engram_layers = tuple(engram_layers)\n"
    "        self.engram_dim = engram_dim\n"
    "        self.engram_buckets_2g = engram_buckets_2g\n"
    "        self.engram_buckets_3g = engram_buckets_3g\n"
    "        self.engram_buckets_4g = engram_buckets_4g\n"
    "        self.engram_buckets_skip = engram_buckets_skip\n"
    "        self.engram_raw_2g = engram_raw_2g\n"
    "        self.engram_raw_3g = engram_raw_3g\n"
    "        self.engram_conv_kernel = engram_conv_kernel\n")

# ---- module (inserted before rotate())
ENGRAM = '''
def causal_doc_dwconv(x: torch.Tensor, weight: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D conv strictly within a document (<eos> reset). From PR #124."""
    seq_len = x.size(1)
    w = weight.to(x.dtype)
    out = x * w[0]
    for s in range(1, min(weight.shape[0], seq_len)):
        x_shift = F.pad(x[:, :-s, :], (0, 0, s, 0))
        same = F.pad((doc_id[:, s:] == doc_id[:, :-s]), (s, 0), value=False).unsqueeze(-1)
        out = out + x_shift * same.to(x.dtype) * w[s]
    return out


class EngramG27(nn.Module):
    """Engram from PR #124 (EngramV8Module): canonical 2g/3g/4g/skip-2g (2 hashes each) + raw 2g/3g,
    key-vs-state scalar gate, causal intra-doc conv. Tables are sparse lookups (1 row/token)."""

    def __init__(self, c) -> None:
        super().__init__()
        self.d = c.hidden_size
        self.eos_id = c.eos_token_id
        e = c.engram_dim
        self.b2, self.b3, self.b4, self.bs = c.engram_buckets_2g, c.engram_buckets_3g, c.engram_buckets_4g, c.engram_buckets_skip
        self.br2, self.br3 = c.engram_raw_2g, c.engram_raw_3g
        self.t2_a = nn.Embedding(self.b2, e)
        self.t2_b = nn.Embedding(self.b2, e)
        self.t3_a = nn.Embedding(self.b3, e)
        self.t3_b = nn.Embedding(self.b3, e)
        self.ts_a = nn.Embedding(self.bs, e)
        self.ts_b = nn.Embedding(self.bs, e)
        self.t4_a = nn.Embedding(self.b4, e)
        self.t4_b = nn.Embedding(self.b4, e)
        self.tr2 = nn.Embedding(self.br2, e)
        self.tr3 = nn.Embedding(self.br3, e)
        cat_dim = 10 * e
        self.w_k = nn.Linear(cat_dim, self.d, bias=False)
        self.w_v = nn.Linear(cat_dim, self.d, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5))
        self.dw_weight = nn.Parameter(torch.zeros(c.engram_conv_kernel, self.d))

    def tables(self):
        return [self.t2_a, self.t2_b, self.t3_a, self.t3_b, self.ts_a, self.ts_b, self.t4_a, self.t4_b, self.tr2, self.tr3]

    def forward(self, h, canon_ids, raw_ids, doc_id):
        eos = self.eos_id
        not_eos = raw_ids.ne(eos)
        same1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False)
        same2 = F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False)
        same3 = F.pad(doc_id[:, 3:] == doc_id[:, :-3], (3, 0), value=False)
        c0 = canon_ids.to(torch.int64)
        c1 = F.pad(c0[:, :-1], (1, 0), value=eos)
        c2 = F.pad(c0[:, :-2], (2, 0), value=eos)
        c3 = F.pad(c0[:, :-3], (3, 0), value=eos)
        v1 = not_eos & same1 & F.pad(not_eos[:, :-1], (1, 0), value=False)
        v2 = v1 & same2 & F.pad(not_eos[:, :-2], (2, 0), value=False)
        v3 = v2 & same3 & F.pad(not_eos[:, :-3], (3, 0), value=False)
        h2a = ((c1 * 1_000_003) ^ (c0 * 92_821 + 17)) % self.b2
        h2b = ((c1 * 2_654_435_761) ^ (c0 * 64_513 + 31337)) % self.b2
        h3a = ((c2 * 1_000_033) ^ (c1 * 193_496_63) ^ (c0 * 83_492_791)) % self.b3
        h3b = ((c2 * 3_245_284_3) ^ (c1 * 499_796_87) ^ (c0 * 15_485_863)) % self.b3
        hsa = ((c2 * 738_560_93) ^ (c0 * 19_349_663 + 997)) % self.bs
        hsb = ((c2 * 83_492_791) ^ (c0 * 1_299_709 + 4219)) % self.bs
        h4a = ((c3 * 49_979_687) ^ (c2 * 15_485_863) ^ (c1 * 1_299_709) ^ (c0 * 92_821 + 53)) % self.b4
        h4b = ((c3 * 83_492_791) ^ (c2 * 32_452_843) ^ (c1 * 64_513) ^ (c0 * 1_000_003 + 7919)) % self.b4
        r0 = raw_ids.to(torch.int64)
        r1 = F.pad(r0[:, :-1], (1, 0), value=eos)
        r2 = F.pad(r0[:, :-2], (2, 0), value=eos)
        hr2 = ((r1 * 2_654_435_761) ^ (r0 * 1_000_003 + 131)) % self.br2
        hr3 = ((r2 * 73_856_093) ^ (r1 * 19_349_663) ^ (r0 * 83_492_791 + 97)) % self.br3
        dt = h.dtype
        m1 = v1.unsqueeze(-1).to(dt)
        m2 = v2.unsqueeze(-1).to(dt)
        m3 = v3.unsqueeze(-1).to(dt)
        feats = [
            self.t2_a(h2a).to(dt) * m1, self.t2_b(h2b).to(dt) * m1,
            self.t3_a(h3a).to(dt) * m2, self.t3_b(h3b).to(dt) * m2,
            self.ts_a(hsa).to(dt) * m2, self.ts_b(hsb).to(dt) * m2,
            self.t4_a(h4a).to(dt) * m3, self.t4_b(h4b).to(dt) * m3,
            self.tr2(hr2).to(dt) * m1, self.tr3(hr3).to(dt) * m2,
        ]
        e_cat = rms_norm(torch.cat(feats, dim=-1))
        k_t = self.w_k(e_cat)
        v_t = self.w_v(e_cat)
        dot = (rms_norm(h).float() * rms_norm(k_t).float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        alpha = torch.sigmoid(dot + self.gate_bias.float()).to(dt)
        gv = alpha * v_t
        gv = gv + F.silu(causal_doc_dwconv(gv, self.dw_weight, doc_id))
        return h + gv * m1


def rotate('''
sub(M, "\ndef rotate(", ENGRAM)

# ---- construct in model __init__ (right after canon_table buffer registration)
sub(M,
    '            self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)\n',
    '            self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)\n'
    '        self.engrams = (\n'
    '            nn.ModuleDict({str(l): EngramG27(c) for l in c.engram_layers})\n'
    '            if len(getattr(c, "engram_layers", ())) > 0 else None\n'
    '        )\n'
    '        if self.engrams is not None:\n'
    '            assert c.lex_v4_tables > 0, "Engram port needs canon_table (lex_v4)"\n')

# ---- init (after the per-layer residual init loop header line that follows calib init)
sub(M,
    "        nn.init.normal_(self.head.weight, 0.0, 0.007)\n",
    "        nn.init.normal_(self.head.weight, 0.0, 0.007)\n"
    "        if getattr(self, 'engrams', None) is not None:\n"
    "            for eg in self.engrams.values():\n"
    "                for tbl in eg.tables():\n"
    "                    nn.init.normal_(tbl.weight, 0.0, 0.01)\n"
    "                nn.init.normal_(eg.w_v.weight, 0.0, res_std)\n"
    "                with torch.no_grad():\n"
    "                    eg.gate_bias.fill_(-1.5)\n"
    "                nn.init.zeros_(eg.dw_weight)\n")

# ---- forward injection before each block
sub(M,
    "        for idx_l, layer in enumerate(self.layers):\n"
    "            if idx_l >= 1 and u_ple is not None and self.lex_ple_gates is not None:\n",
    "        cid_engram = self.canon_table[ids] if self.engrams is not None else None\n"
    "        for idx_l, layer in enumerate(self.layers):\n"
    "            if self.engrams is not None and str(idx_l) in self.engrams:\n"
    "                h = self.engrams[str(idx_l)](h, cid_engram, ids, doc)\n"
    "            if idx_l >= 1 and u_ple is not None and self.lex_ple_gates is not None:\n")

# ---- optimizer groups
O = f"{d}/optim_gen27.py"
sub(O,
    '            if p.ndim != 2 or ".canon_" in name or ".spline_coeff" in name or ".expert_splines." in name:\n',
    '            if p.ndim != 2 or ".canon_" in name or ".spline_coeff" in name or ".expert_splines." in name or (\n'
    '                name.startswith("engrams.") and name.endswith(".dw_weight")\n'
    '            ):\n')
sub(O,
    '            is_sparse_pair = name in ("pairs_a.weight", "pairs_b.weight") or name.startswith("lex_v4_embs.")\n',
    '            is_sparse_pair = name in ("pairs_a.weight", "pairs_b.weight") or name.startswith("lex_v4_embs.") or (\n'
    '                name.startswith("engrams.") and name.split(".")[2] in ("t2_a", "t2_b", "t3_a", "t3_b", "ts_a", "ts_b", "t4_a", "t4_b", "tr2", "tr3")\n'
    '            )\n')

# ---- FLOPs audit: engram tables are sparse (1 row/token active), plus hash index ops
A = f"{d}/flops_audit.py"
sub(A,
    "    return {\n        \"totales\": n_tot,\n",
    "    if getattr(net, \"engrams\", None) is not None:\n"
    "        for eg in net.engrams.values():\n"
    "            for tbl in eg.tables():\n"
    "                inactive += (tbl.num_embeddings - 1) * tbl.embedding_dim\n"
    "    return {\n        \"totales\": n_tot,\n")
sub(A,
    "    idx_flops = 16 * tokens * n_lex_idx\n",
    "    n_lex_idx += 10 * len(getattr(c, \"engram_layers\", ()) or ())\n"
    "    idx_flops = 16 * tokens * n_lex_idx\n")
print("patched engram")
