"""Verify the two-snapshot loader and reconstruct the exact scoring recipe from public files."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import textwrap

from verify_blend import MANIFEST, check, read, require, verify_kit


HERE = Path(__file__).resolve().parent
BASE = "calvoseko/minigolfo-frases-compuerta-s101"
REV = "0e4ca9cbc8262019cdfe802761550058a1fb56ed"
BASE_LOADER = "e9587927b7825229ec83d5e7165a6e3eb6353332ae065e963d60cc4e84ecf174"
SINGLE_SOURCE = "337786aab49a5aaf8c013385ac9e2a8dfb1a29d1cc0e6d2ed7016257fc6ca852"


def original(code):
    # Undo the packaging changes in the first public loader. The hash must
    # match the actual single-snapshot evaluator before adding the blend.
    code = code.split("\n", 2)[2].split("\n\nimport hashlib\nimport json\nfrom pathlib import Path\nimport numpy as np\nDATA=")[0]
    start = code.index("        if self.corpus is None:")
    stop = code.index("        lp, x_final, mix = w7_dist_full(self, input_ids)", start)
    code = code[:start] + code[stop:]
    for key, shape, dtype in (("position", (498500000,), "int32"), ("offset", (33554433,), "int32"),
                              ("corpus", (500500000,), "int16"), ("invalid_bpe", (16384, 16384), "bool")):
        old = f'self.register_buffer("{key}", None, persistent=False)'
        new = f'self.register_buffer("{key}", torch.empty({shape}, dtype=torch.{dtype}))'
        require(code.count(old) == 1, f"Unexpected buffer {key}")
        code = code.replace(old, new)
    require(sha256(code.encode()).hexdigest() == SINGLE_SOURCE, "Wrong single-network source")
    return code


def portable(base, extension):
    # Loading the second neural state after from_pretrained permits using
    # the exact full 75% safetensors file rather than distributing a repack.
    start = extension.index("    def __init__")
    stop = extension.index("    def forward(", start)
    methods = (HERE / "previous.py").read_text(encoding="utf-8")
    code = base + extension[:start] + textwrap.indent(methods, "    ") + "\n\n" + extension[stop:]
    compile(code, "modeling_w7ngj.py", "exec")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory for the original recipe")
    parser.add_argument("--revision", help="Full 40-character Hub commit from envio.json")
    parser.add_argument("--hub", type=Path, help="Use a local snapshot instead of downloading")
    parser.add_argument("--base", type=Path, help="Use a local copy of the single-network Hub repository")
    parser.add_argument("--generate", action="store_true", help="Write the portable loader to a new local staging directory")
    args = parser.parse_args()
    if not args.hub and not (args.revision and len(args.revision) == 40):
        parser.error("Pass --revision or --hub")
    if args.generate and not args.hub:
        parser.error("--generate requires --hub")
    def fetch(filename, base=False):
        root = args.base if base else args.hub
        if root:
            return root / filename
        from huggingface_hub import hf_hub_download
        repo = BASE if base else "calvoseko/minigolfo-mezcla-final-s101"
        return Path(hf_hub_download(repo, filename, revision=REV if base else args.revision, token=False))

    recipe = HERE / "receta"
    manifest = read(recipe / "checks.json", MANIFEST)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(recipe / "checks.json", out / "checks.json")
    path = fetch("ck_100/modeling_w7ngj.py", base=True)
    check(path, BASE_LOADER)
    base = path.read_bytes().decode()
    extension = (HERE / "snapshot.py").read_bytes().decode()
    code = portable(base, extension).encode()
    if args.generate:
        with (args.hub / "ck_100/modeling_w7ngj.py").open("xb") as file:
            file.write(code)
    else:
        require(fetch("ck_100/modeling_w7ngj.py").read_bytes() == code, "Portable loader differs")
    for rel, expected in manifest.items():
        dest = out / rel
        require(dest.resolve().is_relative_to(out.resolve()), "Invalid output path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel == "assets/ck_100/modeling_w7ngj.py":
            dest.write_bytes((original(base) + extension).encode())
        else:
            if rel == "assets/ck_100/config.json":
                src = fetch("ck_100/config.json")
            elif rel == "assets/tokenizer.json":
                src = HERE.parents[1] / "tokenizer/spanislm-16k-baseline/tokenizer.json"
            elif rel == "scores/ck_100.json":
                src = recipe / "scores/manifest-ck_100.json"
            else:
                src = recipe / rel
            shutil.copyfile(src, dest)
        check(dest, expected)
    verify_kit(out)
    print("Portable loader and exact original recipe verified.")


if __name__ == "__main__":
    main()
