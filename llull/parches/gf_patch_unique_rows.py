import sys
for p in sys.argv[1:]:
    s = open(p).read()
    if "--unique-rows" in s:
        print("skip", p); continue
    a = "    segs, lids, is_wiki = open_prefix_shards(args.cache_dir, steps * batch)\n"
    b = a + '''    if args.unique_rows and args.unique_rows < steps * batch:
        # Contest rule (2026-12-30): at most the first N distinct rows, in order; then restart from row 0.
        _U = int(args.unique_rows)
        segs, lids, is_wiki = open_prefix_shards(args.cache_dir, _U)
        _reps = -(-(steps * batch) // _U)
        segs = [(mm, g0 + r * _U, ln) for r in range(_reps) for (mm, g0, ln) in segs]
        lids = np.tile(lids, _reps)[: steps * batch]
        is_wiki = np.tile(is_wiki, _reps)[: steps * batch]
        print("UNIQUE_ROWS:", _U, "passes:", round(steps * batch / _U, 4), "repeated_rows:", steps * batch - _U, flush=True)
'''
    i = s.index('    ap.add_argument("--audit-rows"')
    c = '    ap.add_argument("--unique-rows", type=int, default=None, help="distinct prefix rows; cycle from row 0 when exhausted")\n'
    assert s.count(a) == 1
    s = s[:i] + c + s[i:]
    s = s.replace(a, b)
    open(p, "w").write(s)
    print("patched", p)
