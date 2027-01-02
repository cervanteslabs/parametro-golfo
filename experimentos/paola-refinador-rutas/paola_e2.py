"""E2 de Paola: C2 + mezcla final 0,9·p(ck_100) + 0,1·p(ck_075) de la misma trayectoria (idea de CalvoSeko #288/#289).

Diferencias con su código, solo para caber en 12 GB y sin cambiar las cuentas:
- el corpus, el offset y las posiciones del índice de frases se quedan en la CPU; `lookup` corre allí
  y devuelve sus cuatro tensores a la GPU. `clear_observed` se calcula en la CPU una vez y se sube.
- la segunda red se carga desde el fichero completo de ck_075 de #287 (enlace duro), sin sus tablas,
  que se comparten con ck_100 (son idénticas: tablas R de 500.000 filas).
"""
import argparse, hashlib, json, os, shutil
from pathlib import Path

NEO = Path(r"C:\llm7\golfo\neorichi_287")
PREV_SHA = "429f249eb6cb33f9651a45a758637cce11085d4a65aab6efbf51cb9d1130ad27"
PESO_ANTERIOR = 0.05


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sustituye(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


BLEND = r'''

# Paola E2 · mezcla final de dos estados de la misma trayectoria (idea de CalvoSeko #288/#289, Apache-2.0).
class PaolaMezcla(Gen27W7NGJForCausalLM):
    PESO_ANTERIOR = __PESO__
    SHA_ANTERIOR = "__SHA__"

    def load_previous(self):
        from pathlib import Path
        from safetensors import safe_open
        path = Path(self.config._name_or_path) / "previous.safetensors"
        require(path, self.SHA_ANTERIOR)
        previous = Gen27W7NGJForCausalLM(self.config)
        self.shared_names = [k for k in previous._buffers if k.startswith("ng_")
                             or k in ("corpus", "invalid_bpe", "offset", "position")]
        for name in self.shared_names:
            previous._buffers.pop(name)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keep = {k: f.get_tensor(k) for k in f.keys() if k not in self.shared_names}
        previous.load_state_dict(keep, strict=True, assign=True)
        object.__setattr__(self, "previous", previous.to(next(self.parameters()).device).eval())

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        loaded = super().from_pretrained(*args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        model.load_previous()
        return loaded

    def forward(self, input_ids, labels=None, **kwargs):
        now = super().forward(input_ids=input_ids).logits
        prev = self.previous
        for k in self.shared_names:
            prev._buffers[k] = self._buffers[k]
            prev._non_persistent_buffers_set.add(k)
        prev._admissible = self._admissible
        old = prev(input_ids=input_ids).logits
        lp = torch.logaddexp(now + math.log(1 - self.PESO_ANTERIOR), old + math.log(self.PESO_ANTERIOR))
        lp = lp - lp.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


PaolaMezcla.register_for_auto_class("AutoModelForCausalLM")
'''


def parchea(code):
    # Índice de frases en CPU.
    code = sustituye(code, "                setattr(self, name, tables[name].to(input_ids.device))",
                     "                setattr(self, name, tables[name])  # Paola: el índice se queda en la CPU")
    code = sustituye(code, "            self._admissible=clear_observed(self.invalid_bpe,self.corpus)",
                     "            self._admissible=clear_observed(self.invalid_bpe.cpu(),self.corpus.cpu()).to(lp.device)")
    code = sustituye(code, "def lookup(ids,stream,offset,position,slots=96,depth=32):\n",
                     "def lookup(ids,stream,offset,position,slots=96,depth=32):\n"
                     "    if stream.device!=ids.device:\n"
                     "        # Paola: consulta en la CPU y devuelve el resultado a la GPU.\n"
                     "        return tuple(o.to(ids.device) for o in lookup(ids.to(stream.device),stream,offset,position,slots,depth))\n")
    return code


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--c2", type=Path, required=True, help="carpeta de C2 ya exportada")
    a.add_argument("--dest", type=Path, required=True)
    a.add_argument("--solo-cpu", action="store_true", help="C2 con índice en CPU, sin mezcla (control)")
    x = a.parse_args()
    assert sha(NEO / "ck_075" / "model.safetensors") == PREV_SHA
    x.dest.mkdir(parents=True, exist_ok=False)
    for cut in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        src, o = x.c2 / cut, x.dest / cut
        o.mkdir()
        for f in src.iterdir():
            if f.name in ("modeling_w7ngj.py", "config.json"):
                continue
            os.link(f, o / f.name)
        code = (src / "modeling_w7ngj.py").read_text(encoding="utf8")
        cfg = json.loads((src / "config.json").read_text(encoding="utf8"))
        code = parchea(code)
        if cut == "ck_100" and not x.solo_cpu:
            code += BLEND.replace("__PESO__", repr(PESO_ANTERIOR)).replace("__SHA__", PREV_SHA)
            os.link(NEO / "ck_075" / "model.safetensors", o / "previous.safetensors")
            cfg["architectures"] = ["PaolaMezcla"]
            cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_w7ngj.PaolaMezcla"
        compile(code, "modeling_w7ngj.py", "exec")
        (o / "modeling_w7ngj.py").write_text(code, encoding="utf8", newline="\n")
        (o / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
        print("E2_OK", cut, flush=True)


if __name__ == "__main__":
    main()
