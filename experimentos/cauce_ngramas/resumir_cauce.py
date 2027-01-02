"""Resume resultados BPB y tamaño en disco de Cauce + Engram y Cauce + N-gram PLE."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = ROOT / "resultados" / "cauce_ngramas"
WEIGHTS = {"spanislm_bpb_es": 0.4, "spanislm_bpb_ca": 0.2, "spanislm_bpb_gl": 0.2, "spanislm_bpb_eu": 0.2}
BASELINE_BPB = 1.1688


def dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 ** 2)


def read_bpb(eval_dir: Path):
    files = sorted(eval_dir.rglob("results_*.json"))
    if not files:
        return None
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    res = data.get("results", {})
    vals = {}
    for k in WEIGHTS:
        if k not in res:
            return None
        v = res[k].get("bits_per_byte,none", res[k].get("bits_per_byte"))
        if v is None:
            return None
        vals[k.split("_")[-1]] = float(v)
    ponderado = sum(vals[k.split("_")[-1]] * w for k, w in WEIGHTS.items())
    return dict(ponderado=ponderado, **vals)


def main():
    rows = []
    for name in ("cauce_engram_s101", "cauce_ple_s101"):
        run_dir = OUT_BASE / name
        if not run_dir.exists():
            continue
        size_mb = round(dir_size_mb(run_dir), 1)
        resumen = json.loads((run_dir / "resumen.json").read_text(encoding="utf-8")) if (run_dir / "resumen.json").exists() else {}
        cuts = {}
        for c in ("010", "025", "050", "075", "100"):
            ev = read_bpb(run_dir / "lm_eval" / f"ck_{c}")
            if ev:
                cuts[f"ck_{c}"] = ev
        final = cuts.get("ck_100")
        delta = round(final["ponderado"] - BASELINE_BPB, 4) if final else None
        rows.append(
            dict(
                nombre=name,
                bpb_final=round(final["ponderado"], 4) if final else None,
                delta_baseline=delta,
                detalle_final=final,
                cortes=cuts,
                horas_gpu=round(resumen.get("horas_gpu", 0), 3) if resumen else None,
                vram_max_gib=round(resumen.get("vram_max_gib", 0), 2) if resumen else None,
                tamano_mb=size_mb,
            )
        )
    out_file = OUT_BASE / "resumen_cauce_ngramas.json"
    out_file.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
