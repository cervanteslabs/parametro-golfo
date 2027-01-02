"""Control rápido de un corte empaquetado: causalidad, normalización, lote frente a fila y reinicio.

Por defecto usa dos filas del entrenamiento común (las 499.998 y 499.999); con --ajeno, texto ajeno al
entrenamiento (0 FLOPs de entreno). Nunca toca el examen.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM

ck = Path(sys.argv[1])
tok = np.load(r"C:\llm7\golfo\cache\tokens.npy", mmap_mode="r")
# --ajeno (o --ligero): texto que NO es del entrenamiento (NOTICE y LICENSE del propio paquete, repetidos), así el
# control no gasta FLOPs de entrenamiento. Sin la opción, las filas 499.998 y 499.999 como antes.
ajeno = "--ajeno" in sys.argv or "--ligero" in sys.argv
if ajeno:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(ck / "tokenizer.json"))
    texto = (ck / "NOTICE").read_text(encoding="utf-8") + "\n" + (ck / "LICENSE").read_text(encoding="utf-8")
    ids = tk.encode(texto).ids
    while len(ids) < 2 * 999:
        ids = ids + ids
    bos = int(tok[499998, 0])
    x = torch.tensor([[bos] + ids[:999], [bos] + ids[999:1998]], dtype=torch.long, device="cuda")
else:
    x = torch.tensor(np.array(tok[499998:500000, :1000]).astype(np.int64), device="cuda")
t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(str(ck), trust_remote_code=True, dtype=torch.float32,
                                         device_map={"": "cuda"}).eval()
print("cargado", type(m).__name__, round(time.time() - t0), "s", "texto ajeno" if ajeno else "filas 499998-499999",
      flush=True)
with torch.no_grad():
    a = m(input_ids=x[:1]).logits.float()
    y = x[:1].clone(); y[0, 600:] = (y[0, 600:] + 7) % 16384
    b = m(input_ids=y).logits.float()
    causal = float((a[0, :600] - b[0, :600]).abs().max())
    norma = float((a[0].exp().sum(-1) - 1).abs().max())
    both = m(input_ids=x).logits.float()
    lote = float((both[:1] - a).abs().max())
    again = m(input_ids=x[:1]).logits.float()
    reinicio = float((again - a).abs().max())
    tgt = x[:, 1:]
    nll = float(-both[:, :-1].gather(-1, tgt[..., None]).mean())
print("CONTROL", json.dumps(dict(causal=causal, norma=norma, lote=lote, reinicio=reinicio, nll=nll,
      pico_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))), flush=True)
ok = causal < 1e-4 and norma < 1e-4 and lote < 1e-3 and reinicio < 1e-5
print("CONTROL_OK" if ok else "CONTROL_FALLO", flush=True)
sys.exit(0 if ok else 1)
