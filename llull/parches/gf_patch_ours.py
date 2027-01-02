"""Patch train_gen27.py in /workspace/ours: --cfg-override JSON, --audit-rows, --audit-only."""
import sys

p = sys.argv[1]
s = open(p).read()
if "--cfg-override" in s:
    print("already patched")
    raise SystemExit(0)

a = '    ap.add_argument("--save-raw-ck100", action="store_true")\n'
assert s.count(a) == 1
s = s.replace(a, a + (
    '    ap.add_argument("--cfg-override", type=str, default=None, help="JSON dict of Gen27Config overrides")\n'
    '    ap.add_argument("--audit-rows", type=int, default=0, help="also audit FLOPs at this many rows")\n'
    '    ap.add_argument("--audit-only", action="store_true")\n'
))

b = '    cfg = make_preset_config(args.preset)\n'
assert s.count(b) == 1
s = s.replace(b, b + (
    '    if args.cfg_override:\n'
    '        for k, v in json.loads(args.cfg_override).items():\n'
    '            assert hasattr(cfg, k), f"unknown config key {k}"\n'
    '            setattr(cfg, k, tuple(v) if isinstance(v, list) else v)\n'
    '        print("CFG_OVERRIDE:", args.cfg_override, flush=True)\n'
))

c = '    print("BUDGET_RUN:", json.dumps(budget_run), flush=True)\n'
assert s.count(c) == 1
s = s.replace(c, c + (
    '    if args.audit_rows > 0:\n'
    '        b_full = audit_flops(net, opt, batch, args.audit_rows // batch, SEQ_LEN, device, use_ema=use_ema)\n'
    '        print("BUDGET_FULL:", json.dumps(b_full), flush=True)\n'
    '        if args.audit_only:\n'
    '            raise SystemExit(0 if b_full["within_minigolfo_cap"] else 3)\n'
))
assert "\nimport json" in s
open(p, "w").write(s)
print("patched")
