"""Build the portable Hub loader from the exact evaluated export, without redistributing the corpus."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from verify_release import PINS, PHRASES, check_package, check_model

NROWS = dict(zip(PINS, (76480, 191232, 382464, 500000, 500000), strict=True))
MARKER = '        lp, x_final, mix = w7_dist_full(self, input_ids)'
HOOK = '''        if self.corpus is None:
            # Build the immutable tables once. Never send input tokens to the builder.
            tables = _phrase_tables(self.config._name_or_path)
            for name in ("offset", "position", "invalid_bpe", "corpus"):
                setattr(self, name, tables[name].to(input_ids.device))
'''

RUNTIME = '''
def _index_digest(tables):
    # Recreate the original safetensors header and stream the bytes without
    # a second multi-GB allocation or a persistent copy of the training rows.
    import hashlib
    import json
    import struct
    meta, start = {}, 0
    for name, dtype in (("offset", "I32"), ("position", "I32"), ("corpus", "I16"), ("invalid_bpe", "BOOL")):
        v = tables[name]
        end = start + v.numel() * v.element_size()
        meta[name] = dict(dtype=dtype, shape=list(v.shape), data_offsets=[start, end])
        start = end
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    digest = hashlib.sha256(struct.pack("<Q", len(header)) + header)
    for name in meta:
        digest.update(memoryview(tables[name].numpy()).cast("B"))
    return digest.hexdigest()


def _phrase_tables(model_path):
    from pathlib import Path
    tokenizer = Path(model_path) / "tokenizer.json"
    if not tokenizer.is_file():
        raise FileNotFoundError("Use the local ck_NNN directory with the official tokenizer.json")
    tables = _rebuild_index(_INDEX_ROWS, tokenizer)
    if _index_digest(tables) != _INDEX_DIGEST:
        raise ValueError("The reconstructed training index differs from the scored export")
    return tables
'''


def loader(kit, cut, hashes):
    source = (kit / 'assets' / cut / 'modeling_w7ngj.py').read_text(encoding='utf-8')
    for key in ('position', 'offset', 'corpus', 'invalid_bpe'):
        prefix = f'        self.register_buffer("{key}", '
        source, count = re.subn(re.escape(prefix) + r'torch\.empty\([^\n]+', prefix + 'None, persistent=False)', source)
        assert count == 1
    assert source.count(MARKER) == 1
    source = source.replace(MARKER, HOOK + MARKER)
    rebuild = (kit / 'rebuild.py').read_text(encoding='utf-8')
    bpe = (kit / 'prefix_bpe.py').read_text(encoding='utf-8')
    # Reuse the same four-token hash already bundled with the evaluated model.
    assert 'def hash4(' in source
    module = '\n\nimport hashlib\nimport json\nfrom pathlib import Path\nimport numpy as np\n'
    module += rebuild[rebuild.index('DATA='):rebuild.index('BASE=')]
    module += f'_INDEX_ROWS = {NROWS[cut]}\n_INDEX_DIGEST = "{hashes[PHRASES]}"\n'
    module += bpe[bpe.index('def conflicts('):bpe.index('def invalid(')]
    build = rebuild[rebuild.index('def sha('):rebuild.index('def main(')]
    build = build.replace('def build(n,dest,tokenizer,cpu):', 'def _rebuild_index(n, tokenizer):')
    for line in ('from safetensors.torch import save_file', 'from prefix_bpe import conflicts',
                 'from prefix_index import hash4'):
        build = build.replace('    ' + line + '\n', '')
    build = build.replace('device="cpu" if cpu else "cuda"', 'device="cpu"')
    build = build.replace("from huggingface_hub import hf_hub_download",
                          "from huggingface_hub import hf_hub_download, try_to_load_from_cache")
    start = build.index('    file=Path(hf_hub_download')
    end = build.index('    require(file,', start)
    build = build[:start] + '''    filename = "data/train-00000-of-00004.parquet"
    cached = try_to_load_from_cache(DATA, filename, revision=DREV, repo_type="dataset")
    if not isinstance(cached, str):
        cached = hf_hub_download(DATA, filename, revision=DREV, repo_type="dataset", token=False)
    file = Path(cached)
''' + build[end:]
    build = build.replace('save_file(dict(', 'return dict(').replace('),dest)', ')')
    build = build.replace('def sha(', 'def _phrase_sha(').replace(' or sha(path)', ' or _phrase_sha(path)')
    code = ('# CalvoSeko, 2026. Based on #267. This edition rebuilds and checks the four\n'
            '# phrase buffers on first use. The probability calculation is unchanged.\n'
            + source + module + build + RUNTIME)
    compile(code, 'modeling_w7ngj.py', 'exec')
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    check_package(args.kit)
    for cut in PINS:
        hashes = check_model(args.kit, cut)
        dest = args.out / cut
        dest.mkdir(parents=True, exist_ok=True)
        for file in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
            src = args.kit / 'assets'
            if file != 'tokenizer.json':
                src = src / cut
            shutil.copyfile(src / file, dest / file)
        code = loader(args.kit, cut, hashes)
        (dest / 'modeling_w7ngj.py').write_bytes(code.encode())
        print(cut, hashlib.sha256(code.encode()).hexdigest())


if __name__ == '__main__':
    main()
