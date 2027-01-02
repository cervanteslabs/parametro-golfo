"""Adaptación de carga para la revisión pública con los dos ficheros safetensors originales."""

# Inserted inside SnapshotBlend by assemble.py. Kept outside the probability calculation.
def load_previous(self):
    from pathlib import Path
    from safetensors import safe_open
    path = Path(self.config._name_or_path) / "previous.safetensors"
    require(path, "acf320c2051a7d91aee12f57ab4271afd3fc4e73b93a9a28c13ccc9aa81dd546")
    previous = Gen27W7NGJForCausalLM(self.config)
    self.shared_names = [k for k in previous._buffers if k.startswith("ng_")
                         or k in ("corpus", "invalid_bpe", "offset", "position")]
    for name in self.shared_names:
        previous._buffers.pop(name)
    # The original export checks that all 25 integer n-gram buffers agree.
    # The neural n-gram gates ng_g1, ng_g2 and ng_gh remain separate.
    with safe_open(path, framework="pt", device="cpu") as f:
        keep = {k: f.get_tensor(k) for k in f.keys() if k not in self.shared_names}
    if len(keep) != 463:
        raise ValueError("Unexpected number of tensors in the 75% snapshot")
    previous.load_state_dict(keep, strict=True, assign=True)
    self.previous = previous.to(next(self.parameters()).device).eval()


@classmethod
def from_pretrained(cls, *args, **kwargs):
    loaded = super().from_pretrained(*args, **kwargs)
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    model.load_previous()
    return loaded
