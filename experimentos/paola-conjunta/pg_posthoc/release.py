"""Empaqueta un corte local sin redistribuir las filas del dataset oficial."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def restore_prefix(length: int, digest: str):
    """Recupera solo el prefijo del corte, en orden, y comprueba su identidad."""
    import hashlib

    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                           repo_type="dataset", revision="afaac338583a34e7437504a26f2bfb12f7424285",
                           token=False)
    tokens = np.empty(length, dtype=np.int16)
    pos = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["tokens"]):
        values = batch.column(0).flatten().to_numpy()[:length - pos]
        tokens[pos:pos + len(values)] = values
        pos += len(values)
        if pos == length:
            break
    if pos != length or hashlib.sha256(tokens).hexdigest() != digest:
        raise ValueError("El prefijo del dataset no coincide con el corte")
    return torch.from_numpy(tokens)


def release(src: Path, dst: Path) -> None:
    import inspect

    dst.mkdir(parents=True, exist_ok=False)
    for name in ("configuration_golfo_ultra.py", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json"):
        shutil.copyfile(src / name, dst / name)
    state = load_file(src / "model.safetensors")
    prefix = state.pop("corpus")
    config = json.loads((src / "config.json").read_text())
    shape, dtype = config["posthoc_buffers"].pop("corpus")
    assert shape == list(prefix.shape) and dtype == "int16"
    config["prefix_length"] = prefix.numel()
    config["prefix_sha256"] = hashlib.sha256(prefix.numpy()).hexdigest()
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    name = "modeling_golfo_ultra.py"
    source = (src / name).read_text()
    anchor = "    def retrieve(self, ids):\n"
    if source.count(anchor) != 1:
        raise ValueError("Versión de GolfoUltra incompatible")
    source = source.replace(anchor, anchor + '''        if "corpus" not in self._buffers:
            prefix = restore_prefix(self.config.prefix_length, self.config.prefix_sha256)
            self.register_buffer("corpus", prefix.to(self.position.device), persistent=False)
''')
    source = source.replace("if k in self._buffers}", "if k in self._buffers}\n"
                            '        if "corpus" in self._buffers:\n'
                            '            held["corpus"] = self._buffers.pop("corpus")')
    source = '"""La memoria de frases requiere el primer fichero del dataset oficial (véase README)."""\n' + source
    source += "\n\n" + inspect.getsource(restore_prefix)
    compile(source, name, "exec")
    (dst / name).write_text(source)
    save_file(state, dst / "model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    release(args.src, args.dst)
