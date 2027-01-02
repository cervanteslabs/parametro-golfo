import sys, json
for l in sys.stdin:
    if l.startswith("BUDGET_FULL:"):
        d = json.loads(l.split(":", 1)[1]); p = d["parametros"]
        print("tot=%.1fM act=%.3fM 6nd=%.4e ext=%.4e ok=%s margin=%s%%" % (
            p["totales"] / 1e6, p["activos"] / 1e6, d["flops_6nd_active"], d["flops_extended_causal"],
            d["within_minigolfo_cap"], d["margin_pct"]))
    else:
        print(l.rstrip())
