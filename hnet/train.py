"""Entrenamiento de H-Net en una GPU. Ejecutar desde la raíz de parametro-golfo."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
import torch
from transformers import PreTrainedTokenizerFast
from budget import BATCH, CUTS, LENGTH, LIMIT, SEED, STEPS, verify
from modeling_hnet import HNetConfig, HNetLM
from optim import Optim

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT/"tokenizer/spanislm-16k-baseline/tokenizer.json"
PARQUET = "train-00000-of-00004.parquet"
DATASET = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_data(path):
    import pyarrow.parquet as pq
    if not path:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(DATASET, "data/"+PARQUET, repo_type="dataset", revision=REV))
    if digest(path) != SHA:
        raise ValueError("Huella del parquet distinta de la publicada")
    rows = pq.read_table(path, columns=["tokens"]).column(0).combine_chunks().flatten().to_numpy()
    assert rows.dtype == np.uint16 and 0 < rows.min() and rows.max() < 16384
    return rows.reshape(500_000, LENGTH+1)[:BATCH*STEPS]


def export(model, path):
    tmp = path.with_suffix(".partial")
    model.save_pretrained(tmp, safe_serialization=True)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)
    assert (len(tok), tok.bos_token_id, tok.eos_token_id) == (16384, 0, 1)
    tok.save_pretrained(tmp)
    tmp.replace(path)


def save(path, model, opt, meta, step, elapsed):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=opt.state(), meta=meta, step=step,
                    elapsed=elapsed, rng=torch.get_rng_state()), tmp)
    tmp.replace(path)


def restore(path, model, opt, meta):
    obj = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if obj["meta"] != meta:
        raise ValueError("No coinciden datos, configuración, código o dispositivo")
    model.load_state_dict(obj["model"])
    opt.load(obj["optimizer"])
    torch.set_rng_state(obj["rng"])
    return obj["step"], obj["elapsed"]


def train(args):
    if not __debug__ or BATCH % args.micro or not torch.cuda.is_bf16_supported():
        raise ValueError("Se requiere BF16, Python sin -O y un microlote que divida 128")
    device = torch.cuda.get_device_name()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    assert digest(TOKENIZER) == TOKEN_SHA
    cpu = load_data(args.data)
    rows = torch.from_numpy(cpu.astype(np.int32)).cuda()
    model = HNetLM(HNetConfig()).cuda().train()
    opt = Optim(model)
    costs = verify(model.config)
    assert opt.flops == costs["muon"]
    per_step = sum(costs.values())
    meta = dict(seed=SEED, dataset=DATASET, revision=REV, sha256=SHA, tokenizer=TOKEN_SHA, batch=BATCH,
                length=LENGTH, micro=args.micro, device=device, torch=str(torch.__version__), compile=args.compile,
                params=sum(p.numel() for p in model.parameters()), step_flops=costs, baseline_6nd=LIMIT,
                data_sha=hashlib.sha256(cpu.tobytes()).hexdigest(),
                code={k:digest(Path(__file__).with_name(k)) for k in ("train.py","optim.py","budget.py","modeling_hnet.py")})
    fn = torch.compile(model.objective, fullgraph=True, dynamic=False) if args.compile else model.objective
    resume, log = out/"resume.pt", out/"log.jsonl"
    start, elapsed = restore(resume, model, opt, meta) if resume.exists() else (0, 0.)
    if log.exists() and len(log.read_text().splitlines()) != start:
        raise ValueError("Hay pasos registrados fuera de la copia. Auditar el gasto antes de continuar")
    (out/"config.json").write_text(json.dumps(meta, indent=2))
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    print("inicio", device, meta["params"], per_step*STEPS, "paso", start, flush=True)
    t0 = time.monotonic()
    with log.open("a", buffering=1) as stream:
        for i in range(start, STEPS):
            step = i+1
            if step*per_step > LIMIT:
                raise RuntimeError("Presupuesto agotado")
            model.zero_grad(set_to_none=True)
            scores, counts = [], []
            nll = torch.zeros((), device="cuda")
            for part in rows[i*BATCH:step*BATCH].split(args.micro):
                x = part.long()
                with torch.autocast("cuda", torch.bfloat16):
                    loss, ce, score, keep = fn(x[:, :-1], x[:, 1:])
                (loss*(args.micro/BATCH)).backward()
                nll += ce*(args.micro/BATCH)
                scores.append(score)
                counts.append(keep.sum(1))
                del loss, ce, keep
            # Solo se utiliza información de pasos ya procesados. El umbral es fijo en evaluación.
            all_scores = torch.cat(scores)
            rate = (all_scores > model.threshold).float().mean()
            model.threshold.lerp_(all_scores.median(), .2)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            lr = opt.step(i)
            assert bool((torch.cat(counts) == LENGTH//2).all())
            seconds = elapsed + time.monotonic()-t0
            rec = dict(step=step, tokens=step*BATCH*LENGTH, flops=step*per_step, nll=float(nll), grad=float(grad),
                       lr=lr, threshold=float(model.threshold), rate=float(rate), seconds=seconds)
            print(json.dumps(rec, allow_nan=False, separators=(",",":")), file=stream)
            if step < 4 or step % 25 == 0 or step in CUTS:
                print(step, round(seconds,1), round(rec["nll"],5), round(rec["grad"],3),
                      round(rec["rate"],3), round(rec["tokens"]/seconds), torch.cuda.max_memory_allocated()//2**20, flush=True)
            if step in CUTS:
                export(model, out/f"ck_{CUTS[step]:03d}")
            if step in CUTS or step % 125 == 0 or stop:
                save(resume, model, opt, meta, step, elapsed+time.monotonic()-t0)
            if stop and step < STEPS:
                print("pausa",step,flush=True)
                return
    seconds = elapsed+time.monotonic()-t0
    info = dict(**meta, steps=STEPS, tokens=STEPS*BATCH*LENGTH, chunks=STEPS*BATCH*LENGTH//2,
                flops=per_step*STEPS, seconds=seconds, gpu_hours=seconds/3600,
                tokens_s=STEPS*BATCH*LENGTH/seconds, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (out/"summary.json").write_text(json.dumps(info, indent=2))
    print("fin",info["flops"],info["seconds"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT/"resultados/hnet/mini-s101")
    p.add_argument("--data", type=Path)
    p.add_argument("--micro", type=int, default=32)
    p.add_argument("--compile", action="store_true")
    train(p.parse_args())
