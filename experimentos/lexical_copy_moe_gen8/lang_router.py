"""Detector causal ligero de idioma por tabla LUT para balanceo MoE durante entrenamiento.

El dataset oficial `rubenfb23/parametro-golfo-train` solo expone IDs de tokens (`columns=["tokens"]`)
sin metadatos de idioma por fila. Este modulo construye una tabla exclusiva de palabras funcion
cerradas estrictamente desde el `tokenizer.json` oficial (cero datos de validacion o examen) y
calcula pesos causales intra-documento para balancear el enrutado MoE (`40/20/20/20 * byte^0.35`)
exclusivamente durante el entrenamiento. Nunca se usa en inferencia ni en evaluacion.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from modeling import _decode_bytelevel_piece

LANGS = ("es", "ca", "gl", "eu")
TARGET_WEIGHTS = (0.40, 0.20, 0.20, 0.20)
TRAIN_QUOTAS = (0.70, 0.10, 0.10, 0.10)

_RAW_MARKERS: dict[str, set[str]] = {
    "es": {
        "los", "las", "pero", "más", "también", "puede", "pueden",
        "estos", "estas", "están", "había", "fue", "sido",
        "muy", "cuando", "donde", "esto",
    },
    "ca": {
        "els", "amb", "però", "més", "dels", "pels", "aquest",
        "aquesta", "aquests", "aquestes", "també", "fins", "està",
        "havia", "molt", "sense", "quan", "perquè", "seva", "seves",
        "mateix", "això", "només", "dins", "segons", "tots", "totes",
    },
    "gl": {
        "cun", "cunha", "máis", "pola", "polas", "tamén", "cando", "onde",
        "moi", "moito", "estes", "non", "foi", "súa", "dende", "coa",
        "coas", "unha", "isto", "nesta", "neste", "polo",
    },
    "eu": {
        "eta", "ere", "izan", "dira", "duen", "ziren", "zuen", "baina",
        "dago", "daude", "egin", "dute", "dugu", "behar", "hori", "hau",
        "horrek", "bere", "berez", "ezin", "nahi", "guztiak", "batzuk",
        "artean", "bezala", "baino", "gabe", "arabera", "bidez", "orain",
        "gero", "delako",
    },
}


class CausalLangRouterWeighter(nn.Module):
    """Calcula pesos causales intra-documento `[B, T]` para balanceo MoE."""

    def __init__(
        self,
        tokenizer_dir: str | Path,
        vocab_size: int = 16384,
        eos_token_id: int = 1,
        byte_exp: float = 0.35,
        target_weights: tuple[float, float, float, float] = TARGET_WEIGHTS,
        train_quotas: tuple[float, float, float, float] = TRAIN_QUOTAS,
        default_bytes_per_tok: tuple[float, float, float, float] = (4.1967, 3.5109, 3.9753, 3.6189),
    ) -> None:
        super().__init__()
        self.eos_token_id = int(eos_token_id)
        self.byte_exp = float(byte_exp)
        lut = torch.zeros((vocab_size, 4), dtype=torch.float32)

        tok_json = Path(tokenizer_dir) / "tokenizer.json"
        if tok_json.is_file():
            data = json.loads(tok_json.read_text(encoding="utf-8"))
            vocab = data.get("model", {}).get("vocab", {})
            id2s = [""] * vocab_size
            for piece, tid in vocab.items():
                t = int(tid)
                if 0 <= t < vocab_size:
                    id2s[t] = _decode_bytelevel_piece(str(piece))

            exclusive = {
                lang: _RAW_MARKERS[lang]
                - set().union(*(_RAW_MARKERS[o] for o in LANGS if o != lang))
                for lang in LANGS
            }
            for li, lang in enumerate(LANGS):
                for tid in range(min(11, vocab_size), vocab_size):
                    s = id2s[tid]
                    sl = s.strip().lower()
                    if s.startswith(" ") and sl in exclusive[lang]:
                        if s.strip().isupper() and len(sl) <= 3:
                            continue
                        lut[tid, li] = 1.0
                    elif lang == "ca" and s in (" l'", " d'", " s'", " n'", "l'", "d'", "s'", "n'", "·"):
                        lut[tid, li] = 1.5

        raw_w = [
            (tw / max(tq, 1e-6)) * (max(bt, 1.0) ** self.byte_exp)
            for tw, tq, bt in zip(target_weights, train_quotas, default_bytes_per_tok, strict=True)
        ]
        denom = sum(tq * w for tq, w in zip(train_quotas, raw_w, strict=True))
        lang_w = torch.tensor([w / max(denom, 1e-6) for w in raw_w], dtype=torch.float32)
        prior = torch.tensor(train_quotas, dtype=torch.float32).view(1, 1, 4)

        self.register_buffer("marker_lut", lut, persistent=False)
        self.register_buffer("lang_weights", lang_w, persistent=False)
        self.register_buffer("prior", prior, persistent=False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Devuelve pesos causales `[B, T]` calibrados a media global ~1.0."""
        B, T = input_ids.shape
        hits = self.marker_lut[input_ids]
        is_new_doc = input_ids == self.eos_token_id
        csum = hits.cumsum(dim=1)
        doc_start_pos = torch.where(
            is_new_doc,
            torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T),
            torch.zeros((B, T), device=input_ids.device, dtype=torch.long),
        )
        cur_start = doc_start_pos.cummax(dim=1)[0]
        prev_idx = (cur_start - 1).clamp_min(0)
        has_prev = cur_start > 0
        offset = csum.gather(1, prev_idx.unsqueeze(-1).expand(B, T, 4))
        doc_csum = csum - torch.where(has_prev.unsqueeze(-1), offset, torch.zeros_like(offset))
        total_hits = doc_csum.sum(dim=-1)
        probs = (doc_csum + self.prior) / (total_hits.unsqueeze(-1) + 1.0)
        return (probs * self.lang_weights.view(1, 1, 4)).sum(dim=-1)
