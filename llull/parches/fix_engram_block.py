import sys
p = sys.argv[1]
s = open(p).read()
blk = ('        self.engrams = (\n'
       '            nn.ModuleDict({str(l): EngramG27(c) for l in c.engram_layers})\n'
       '            if len(getattr(c, "engram_layers", ())) > 0 else None\n'
       '        )\n'
       '        if self.engrams is not None:\n'
       '            assert c.lex_v4_tables > 0, "Engram port needs canon_table (lex_v4)"\n')
anchor = '        if c.dual_bigrams and c.lex_v4_tables == 0:\n'
if s.count(blk) == 0 and 'self.engrams = (' in s:
    print("already fixed"); raise SystemExit(0)
assert s.count(blk) == 1 and s.count(anchor) == 1
s = s.replace(blk, '')
s = s.replace(anchor, blk + anchor)
open(p, 'w').write(s)
print("fixed", p)
