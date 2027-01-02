"""Local end-to-end verification of downloaded KAN v4 Minigolfo artifacts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb

from .audit import BATCH, T, audit
from .train import diagnostic


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("resultados/kan_v4")
    out = root / "s101"
    sums_path = root / "SHA256SUMS"
    assert sums_path.exists(), f"Missing {sums_path}"
    checked = 0
    for line in sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected_sha, rel = line.split("  ", 1)
        p = root / rel
        assert p.is_file(), f"Missing file from SHA256SUMS: {p}"
        with p.open("rb") as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
        assert got == expected_sha, f"SHA mismatch for {rel}: {got} != {expected_sha}"
        checked += 1
    print(f"SHA256SUMS OK ({checked} files)", flush=True)

    summary = read(out / "resumen.json")
    mb = summary.get("microbatch", BATCH)
    report = audit(microbatch=mb)
    assert read(out / "audit.json") == report
    assert all(summary[k] == v for k, v in report.items())

    records = {
        r["step"]: r
        for r in map(json.loads, (out / "log.jsonl").read_text().splitlines())
    }
    results = {}
    for ck, step in report["cuts"].items():
        assert records[step]["tokens"] == step * BATCH * T
        path = out / ck
        net = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
        assert sum(p.numel() for p in net.parameters()) == report["params"]
        assert all(torch.isfinite(p).all() for p in net.parameters())
        diag = diagnostic(net)
        assert abs(diag["curve_rmse"] - read(path / "curves.json")["curve_rmse"]) < 1e-5
        with torch.no_grad():
            assert torch.isfinite(net(torch.tensor([[1, 2, 3]])).logits).all()
        dest = root / "eval_bpb" / ck
        subprocess.run(
            [sys.executable, "evals/bpb_heldout/tools/bpb_ponderado.py", str(dest)],
            check=True,
        )
        [file] = dest.rglob("results_*.json")
        data = read(file)
        assert ck in str(data["config"]["model_args"])
        scores = validar_bpb(data, read(MANIFEST))
        weighted = sum(scores[k] * v for k, v in PESOS.items())
        results[ck] = dict(
            step=step,
            tokens=step * BATCH * T,
            **scores,
            weighted=weighted,
            delta_vs_base=weighted - 1.1688,
            rmse=diag["curve_rmse"],
        )
    (root / "scores.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
