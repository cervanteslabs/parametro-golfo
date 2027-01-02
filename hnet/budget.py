"""Coste de las multiplicaciones activas, incluido el trabajo de Muon."""
import math

STEPS, BATCH, LENGTH, SEED = 3906, 128, 1000, 101
LIMIT = 6*97_638_912*499_968_000
CUTS = {round(STEPS*p/100): p for p in (10, 25, 50, 75, 100)}
NS = 5


def muon_flops(shapes):
    return 2*NS*sum(m*m*(2*n+m) for m, n in map(sorted, shapes))


def cost(c, t=LENGTH, batch=BATCH):
    d, k, w = c.hidden_size, t//2, c.inner
    assert t % 20 == 0
    shapes = []
    macs = {}
    for name, width, n, ff, length in (("exterior", d, c.outer_layers*2, c.ff, t),
                                        ("interior", w, c.inner_layers, c.inner_ff, k)):
        mats = [(3*width, width), (width, width), (ff, width), (width, ff)]*n
        shapes.extend(mats)
        macs[name] = length*sum(a*b for a, b in mats)
        macs["atencion_"+name] = n*width*length*(length+1)
    blocks = math.ceil(k/32)
    macs.update(lexico=t*d*(c.lexical+1), salida=t*d*c.vocab_size,
                router=t*(2*d*d+d)+(t-1)*d, puente=2*k*d*w+t*d*d,
                ema=d*(1024*blocks+blocks**2), copia=t*d*(3*c.pointer+1)+c.pointer*t*t)
    return {**{k: 6*batch*v for k,v in macs.items()}, "muon": muon_flops(shapes)}


def verify(c):
    charge = cost(c)
    assert sum(charge.values())*STEPS <= LIMIT
    return charge
