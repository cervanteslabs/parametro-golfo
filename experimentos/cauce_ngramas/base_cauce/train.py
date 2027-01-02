"""Entrena Cauce en una GPU con el prefijo oficial de MiniGolfo."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_cauce import CauceConfig, CauceLM
from optim import Optim

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
T = 1000


def plan(libre, lexico=False):
    batch = 25 if lexico else 50 if libre else 100
    steps = 500000//batch
    return batch, steps, {steps*p//100: p for p in (10, 25, 50, 75, 100)}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows():
    p = hf_hub_download(DATA, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REV)
    if digest(p) != "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766":
        raise ValueError("Parquet incorrecto")
    col = pq.read_table(p, columns=["tokens"]).column(0).combine_chunks()
    return torch.from_numpy(col.flatten().to_numpy().reshape(500000, T+1).astype("int32"))


def budget(model, opt):
    c = model.config
    n = sum(p.numel() for p in model.parameters())
    batch, steps, _ = plan(not c.tie_word_embeddings, c.pairs)
    tokens = batch*T*steps
    # QK y AV causales, más QK de copia densa antes de enmascarar.
    attn = (T+1)*c.hidden_size*c.num_hidden_layers + T*c.pointer
    # La tabla de entrada independiente se indexa. La matriz de salida sí se multiplica.
    lookup = 0 if c.tie_word_embeddings else model.tokens.weight.numel()
    if c.pairs:
        lookup += model.pairs.weight.numel()
    sparse = [l for l in model.layers if l.router is not None]
    router = sum(l.router.weight.numel() for l in sparse)
    # Una pareja de proyecciones por token. Muon actualiza todas.
    active = n - sum(2*(len(l.expand)-1)*l.up.weight.numel() for l in sparse)
    parts = dict(modelo=6*(active-lookup-router)*tokens, atencion=6*attn*tokens, muon=opt.flops()*steps)
    if sparse:
        parts.update(router=6*router*tokens)
    if c.pairs:
        parts.update(ema=3*n*steps, indices=16*tokens)
    if max(6*active*tokens, sum(parts.values())) > 3*10**17 or tokens > 500_000_000:
        raise ValueError("Fuera del presupuesto de MiniGolfo")
    return dict(parametros=n, activos=active, tokens=tokens, flops_6nd=6*active*tokens, flops=sum(parts.values()), desglose=parts)


def configuration(libre, lexico=False, expertos=False):
    extra = dict(intermediate_size=2176, pairs=65536) if lexico else {}
    if expertos:
        extra.update(expertos=True, intermediate_size=1920 if lexico else 2304)
    return CauceConfig(tie_word_embeddings=not libre, xsa=libre, gated=libre, **extra)


def train(out, seed, micro, stop, compile_blocks, libre, lexico, expertos=False):
    batch_size, steps, cuts = plan(libre, lexico)
    stop = steps if stop is None else stop
    if micro < 1 or batch_size % micro or not 1 <= stop <= steps:
        raise ValueError("Microlote o paso final inválido")
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)
    data = rows()
    torch.manual_seed(seed)
    net = CauceLM(configuration(libre, lexico, expertos)).cuda().train()
    ema = {k: v.clone() for k, v in net.state_dict().items()} if lexico else None
    opt = Optim(net, batch_size)
    cfg = dict(semilla=seed, lote=batch_size, micro=micro, contexto=T, pasos=steps, compilar=compile_blocks, libre=libre,
               lexico=lexico, expertos=expertos, dataset=DATA, revision=REV, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py", "modeling_cauce.py", "optim.py")},
               **budget(net, opt))
    out.mkdir(exist_ok=True, parents=True)
    resume, log = out/"resume.pt", out/"log.jsonl"
    start, elapsed = 0, 0.
    if (out/"resumen.json").exists():
        raise FileExistsError("La ejecución ya terminó")
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["cfg"] != cfg:
            raise ValueError("Reanudación incompatible")
        net.load_state_dict(saved["model"])
        if lexico:
            ema = {k: v.cuda() for k, v in saved["ema"].items()}
        opt.adam.load_state_dict(saved["adam"])
        for dst, src in zip(opt.buffers, saved["muon"], strict=True):
            dst.copy_(src)
        start, elapsed = saved["step"], saved["elapsed"]
        del saved
    if log.exists() and log.stat().st_size and json.loads(log.read_text().splitlines()[-1])["paso"] != start:
        raise ValueError("El registro no termina en el paso de reanudación")
    if start >= stop:
        raise ValueError("El paso final debe ser posterior al guardado")
    if compile_blocks:
        for layer in net.layers:
            layer.compile(dynamic=False)
    print(json.dumps(cfg), flush=True)
    params = list(net.state_dict().values())
    (out/"receta.json").write_text(json.dumps(cfg, indent=2))
    t0 = time.monotonic() - elapsed
    with log.open("a", buffering=1) as stream:
        for i in range(start, stop):
            step = i+1
            net.zero_grad(set_to_none=True)
            loss = torch.zeros((), device="cuda")
            for chunk in data[i*batch_size:step*batch_size].split(micro):
                batch = chunk.to("cuda", dtype=torch.long, non_blocking=True)
                with torch.autocast("cuda", torch.bfloat16):
                    part = net.objective(batch[:, :-1], batch[:, 1:]) * (micro/batch_size)
                part.backward()
                loss += part.detach()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            lr = opt.step(i, steps)
            if lexico:
                torch._foreach_lerp_(list(ema.values()), params, max(1/step, .005))
            if step <= 3 or step % 25 == 0 or step in cuts or step == stop:
                torch.cuda.synchronize()
                elapsed = time.monotonic()-t0
                rec = dict(paso=step, tokens=step*batch_size*T, perdida=loss.item(), grad=grad.item(), lr=lr,
                           segundos=elapsed, vram_gib=torch.cuda.max_memory_allocated()/2**30)
                line = json.dumps(rec, allow_nan=False)
                print(line, file=stream)
                print(line, flush=True)
            if step in cuts or step == stop:
                name = f"ck_{cuts[step]:03d}" if step in cuts else f"prueba_{step}"
                tmp = out/(name+".tmp")
                net.save_pretrained(tmp, state_dict=ema)
                tok.save_pretrained(tmp)
                tmp.rename(out/name)
                if step != steps:
                    torch.save(dict(cfg=cfg, step=step, elapsed=elapsed, model=net.state_dict(), ema=ema,
                                    adam=opt.adam.state_dict(), muon=opt.buffers), out/"resume.tmp")
                    (out/"resume.tmp").replace(resume)
                print("checkpoint", name, flush=True)
    if stop == steps and start < stop:
        summary = dict(**cfg, segundos=elapsed, horas_gpu=elapsed/3600, tokens_por_s=round(cfg["tokens"]/elapsed),
                       vram_max_gib=max(json.loads(line)["vram_gib"] for line in log.read_text().splitlines()))
        (out/"resumen.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--micro", type=int)
    ap.add_argument("--hasta", type=int)
    ap.add_argument("--libre", action="store_true")
    ap.add_argument("--expertos", action="store_true")
    ap.add_argument("--lexico", action="store_true")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--sin-compilar", action="store_true")
    args = ap.parse_args()
    name = "cauce-lexico" if args.lexico else "cauce-libre" if args.libre else "cauce"
    if args.expertos:
        name = "cauce-lexico-expertos" if args.lexico else "cauce-expertos"
    micro = args.micro if args.micro is not None else 25 if args.lexico else 50
    train(args.salida or ROOT/f"resultados/{name}/s{args.semilla}", args.semilla, micro,
          args.hasta, not args.sin_compilar, args.libre or args.lexico or args.expertos, args.lexico, args.expertos)
