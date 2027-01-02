import sys, torch
a, b = torch.load(sys.argv[1], weights_only=False), torch.load(sys.argv[2], weights_only=False)
ok = True
d = (a["logits"] - b["logits"]).abs().max().item(); print("max|dlogits| =", d); ok &= d == 0.0
print("loss", a["loss"], b["loss"]); ok &= a["loss"] == b["loss"]
ok &= a["params"] == b["params"]; print("same params/shapes:", a["params"] == b["params"])
gd = max(abs(a["grads"][k] - b["grads"].get(k, -1)) for k in a["grads"]); print("max grad-norm diff =", gd); ok &= gd == 0.0 and a["grads"].keys() == b["grads"].keys()
ok &= a["split"] == b["split"]; print("same optimizer split:", a["split"] == b["split"])
print("EQUIVALENT" if ok else "DIFFERENT")
