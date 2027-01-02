"""C2 de Paola: frases, pares BPE y compuerta de CalvoSeko (#283, Apache-2.0) sobre los pesos de Neorichi (#287).

ajuste  : reajusta la compuerta de 483 parámetros con la red #287 congelada, con el mismo
          procedimiento de fit_gate.py (filas 191.232-192.255 y 382.464-383.487, semilla 101,
          AdamW lr 0,004, wd 0,01, clip 0,1, EMA 0,02, lote 2). Única diferencia: la red se
          evalúa fila a fila y con expertos por bloques (compacto) para caber en 12 GB.
exporta : monta los cinco cortes: pesos de #287 (enlace duro) + config y modelado de CalvoSeko,
          con la compuerta reajustada en los cortes que la usan.
"""
import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path

KIT = Path(r"C:\llm7\golfo\calvoseko_kit")
CSHF = Path(r"C:\llm7\golfo\calvoseko_hf")
NEO = Path(r"C:\llm7\golfo\neorichi_287")
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "receta"))
sys.path.insert(0, r"C:\llm7\golfo\paola_casa\codigo")

CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
STAGES = {"ck_025": 191_232, "ck_050": 382_464}   # tramo -> primera fila (igual que CalvoSeko)
USES = {"ck_050": "ck_025", "ck_075": "ck_050", "ck_100": "ck_050"}  # corte -> compuerta tras ese tramo
ROWS = 1024
DATA = ("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
        "afaac338583a34e7437504a26f2bfb12f7424285")
SHARD_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compacto_cs(s):
    """El mismo cambio de compacto.py (expertos FP32 por bloques de 128 y lote fila a fila)."""
    a = "                w_u_sel = self.w_up[top_idx]"
    assert s.count(a) == 1
    i = s.index(a)
    j = s.index("            else:", i)
    s = s[:i] + '''                # Paola: FP32 por bloques. Evita reunir dos tensores de ~2 GB por fila.
                parts = []
                for off in range(0, n_tok, 128):
                    sl = slice(off, off+128)
                    ids_exp = top_idx[sl]
                    mid = torch.einsum("nd,nkhd->nkh", x[sl].float(), self.w_up[ids_exp].float())
                    mid = apply_spline_kan7(mid, self.moe_spline_coeff)
                    sel = torch.einsum("nkh,nkdh->nkd", mid, self.w_down[ids_exp].float())
                    parts.append((sel * top_w[sl].float().unsqueeze(-1)).sum(dim=1).to(x.dtype))
                out = torch.cat(parts,dim=0)
''' + s[j:]
    needle = "        lp, x_final, mix = w7_dist_full(self, input_ids)"
    assert s.count(needle) == 1
    return s.replace(needle, '''        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= 1000:
            raise ValueError("Ventana fuera de 1..1000")
        if input_ids.size(0)>1:
            lp=torch.cat([Gen27W7NGJForCausalLM.forward(self,row.contiguous()).logits
                          for row in input_ids.split(1)],dim=0)
            loss = None if labels is None else F.nll_loss(
                lp[:,:-1].reshape(-1,lp.size(-1)),labels[:,1:].reshape(-1))
            return CausalLMOutput(logits=lp,loss=loss)
        lp, x_final, mix = w7_dist_full(self, input_ids)''')


def shard():
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download(DATA[0], DATA[1], revision=DATA[2], repo_type="dataset", token=False))
    assert sha(p) == SHARD_SHA
    return p


def ajuste(out):
    import torch
    from compacto import compacto
    from gate import Gate, feature_pack
    from fit_gate import training_data, initialize, state
    from rebuild import build
    from transformers import AutoModelForCausalLM
    out.mkdir(parents=True, exist_ok=False)
    shp = shard()
    gate, ema, opt = initialize("cuda")
    for cut, first in STAGES.items():
        base = out / f"base_{cut}"
        base.mkdir()
        os.link(NEO / cut / "model.safetensors", base / "model.safetensors")
        for n in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(NEO / cut / n, base / n)
        (base / "modeling_w7ngj.py").write_text(
            compacto((NEO / cut / "modeling_w7ngj.py").read_text(encoding="utf8")), encoding="utf8", newline="\n")
        net, info = AutoModelForCausalLM.from_pretrained(base.resolve(), trust_remote_code=True,
            local_files_only=True, use_safetensors=True, output_loading_info=True)
        assert not any(info.values()), info
        net = net.requires_grad_(False).eval().cuda()
        idx_file = out / f"indice_{cut}.safetensors"
        build(first, idx_file, KIT / "receta" / "assets" / "tokenizer.json" if (KIT / "receta/assets/tokenizer.json").exists()
              else NEO / cut / "tokenizer.json", True)
        from safetensors.torch import load_file
        index = load_file(idx_file, device="cuda:0")
        inputs, weights = training_data(shp, first)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        hist = []
        for i, x in enumerate(inputs.split(2)):
            ids = x[:, :-1].contiguous()
            target = x[:, 1:, None]
            with torch.no_grad():
                lp = torch.cat([net(input_ids=r.contiguous()).logits for r in ids.split(1)], 0)
                pack = feature_pack(ids, lp, index)
                ref = -gate(lp, pack, "fixed").gather(2, target).mean()
            opt.zero_grad(set_to_none=True)
            loss = -gate(lp, pack).gather(2, target).squeeze(-1).mean(1)
            ((loss * weights[i*2:i*2+2]).mean()).backward()
            g = torch.nn.utils.clip_grad_norm_(gate.parameters(), .1, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for m, p in zip(ema.parameters(), gate.parameters(), strict=True):
                    m.lerp_(p, .02)
            hist.append([float(loss.detach().mean()), float(ref), float(g)])
            if i % 64 == 0:
                print(f"{cut} lote {i+1}/{ROWS//2} nll {hist[-1][0]:.4f} fija {hist[-1][1]:.4f} "
                      f"pico {torch.cuda.max_memory_allocated()/2**30:.2f} GiB {time.monotonic()-t0:.0f}s", flush=True)
        res = dict(cut=cut, first=first, rows=ROWS, seconds=time.monotonic()-t0,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30, history=hist,
                   raw=state(gate), ema=state(ema), seed=101, params=483)
        (out / f"gate-{cut}.json").write_text(json.dumps(res), encoding="utf8")
        del net, index, inputs
        torch.cuda.empty_cache()
        idx_file.unlink()
        shutil.rmtree(base)
        print("AJUSTE_OK", cut, flush=True)


def exporta(fits, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for cut in CUTS:
        o = dest / cut
        o.mkdir()
        os.link(NEO / cut / "model.safetensors", o / "model.safetensors")
        for n in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(CSHF / cut / n, o / n)
        assert sha(o / "tokenizer.json") == sha(NEO / cut / "tokenizer.json")
        (o / "modeling_w7ngj.py").write_text(compacto_cs((CSHF / cut / "modeling_w7ngj.py").read_text(encoding="utf8")),
                                             encoding="utf8", newline="\n")
        cfg = json.loads((CSHF / cut / "config.json").read_text(encoding="utf8"))
        neo = json.loads((NEO / cut / "config.json").read_text(encoding="utf8"))
        assert cfg["ngram_sizes"] == neo["ngram_sizes"], f"tablas distintas en {cut}"
        if cut in USES and fits is not None:
            g = json.loads((fits / f"gate-{USES[cut]}.json").read_text(encoding="utf8"))["ema"]
            assert set(g) == set(cfg["readout_weights"])
            cfg["readout_weights"] = g
        (o / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
        for n in ("NOTICE", "LICENSE"):
            src = KIT / "receta" / n
            if src.exists():
                shutil.copyfile(src, o / n)
        print("EXPORTA_OK", cut, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("modo", choices=["ajuste", "exporta"])
    a.add_argument("--fits", type=Path)
    a.add_argument("--dest", type=Path, required=True)
    a.add_argument("--sin-reajuste", action="store_true")
    x = a.parse_args()
    if x.modo == "ajuste":
        ajuste(x.dest)
    else:
        exporta(None if x.sin_reajuste else x.fits, x.dest)
