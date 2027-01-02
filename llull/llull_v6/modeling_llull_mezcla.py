# llull-mezcla: mezcla de probabilidades entre dos cortes de una misma trayectoria.
# Autor: Greg3001. Licencia: Apache-2.0.
#
# Idea de la mezcla final con el corte del 75 %: CalvoSeko (#288/#289); también en #318.
# Este archivo no contiene código de esos envíos: solo carga dos modelos causales
# de Hugging Face que ya devuelven log-probabilidades normalizadas y las combina
#     log p = log((1 - a) * p_final + a * p_prev)
# con logaddexp, posición a posición. No añade parámetros ni se ajusta con datos.
import importlib.util
import json
import math
import os
import sys
import tempfile

import torch
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class LlullMezclaConfig(PretrainedConfig):
    model_type = "llull_mezcla"

    def __init__(self, alpha=0.05, final_prefix="final__", prev_prefix="prev__", final_config=None,
                 prev_config=None, vocab_size=16384, online=False, online_temps=(0.9, 1.1),
                 online_w0=(0.91, 0.05, 0.02, 0.02), online_eta=1.0, online_gamma=0.001, online_reset_id=1,
                 route_mix=None, prev_route_mix=None, prev_chunk=None, route_style="picaro", **kwargs):
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        # Mezclador en línea (apagado por defecto; con online=False la salida es la mezcla fija de siempre).
        self.online = bool(online)
        self.online_temps = [float(t) for t in online_temps]
        self.online_w0 = [float(w) for w in online_w0]
        self.online_eta = float(online_eta)
        self.online_gamma = float(online_gamma)
        self.online_reset_id = int(online_reset_id)
        # Mezcla de rutas de expertos en el modelo final (apagada por defecto: None).
        # Lista de [modo, top_k o None, peso]; modo en {None, "swap67", "top7"} y top_k cambia moe_topk de cada capa.
        # Idea: VictorUceda (#304, «todas@0,5») y Neorichi (#320/#321, 6 rutas); implementación propia.
        self.route_mix = route_mix
        # Mezcla de rutas en el modelo previo (apagada por defecto): lista de [top_k o None, peso].
        self.prev_route_mix = prev_route_mix
        # Filas por trozo al pasar el previo (None = lote entero; solo ahorra memoria).
        self.prev_chunk = prev_chunk
        # "picaro": rutas vía _set_route_override/_base_dist_full_v6; "marea": rutas vía el argumento route del forward.
        self.route_style = route_style
        self.final_prefix = final_prefix
        self.prev_prefix = prev_prefix
        self.final_config = final_config or {}
        self.prev_config = prev_config or {}
        self.vocab_size = vocab_size


def _dtype(kwargs):
    dt = kwargs.get("torch_dtype", None) or kwargs.get("dtype", None) or torch.float32
    if isinstance(dt, str):
        dt = torch.float32 if dt == "auto" else getattr(torch, dt)
    return dt


def _resolve_dir(path, kwargs):
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=path, revision=kwargs.get("revision", None))


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def _stage(root, prefix, sub_cfg):
    """Carpeta temporal con la forma que espera el modelo original (enlaces simbólicos, sin copiar pesos).

    La carpeta publicada es plana, como exigen las herramientas oficiales: los archivos de cada
    modelo llevan un prefijo (final__, prev__) y su config.json va dentro del nuestro.
    """
    tmp = tempfile.mkdtemp(prefix="llull_mezcla_" + prefix.strip("_") + "_")
    for name in sorted(os.listdir(root)):
        if name.startswith(prefix):
            os.symlink(os.path.abspath(os.path.join(root, name)), os.path.join(tmp, name[len(prefix):]))
    for name in TOKENIZER_FILES:
        src = os.path.join(root, name)
        if os.path.isfile(src) and not os.path.exists(os.path.join(tmp, name)):
            os.symlink(os.path.abspath(src), os.path.join(tmp, name))
    with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(sub_cfg, fh)
    return tmp


def _instalar_rutas(model, receta):
    """Sustituye en el modelo final la mezcla de 3 rutas (Inner3) por la receta dada.

    Reutiliza la maquinaria del propio modelo: _set_route_override(modo) y el atributo moe_topk de cada capa.
    Mezcla las distribuciones base en probabilidad y los estados/compuertas linealmente, con los mismos pesos.
    """
    capas = list(model.layers)
    k0 = [c.moe_topk for c in capas]
    base = model._base_dist_full_v6
    tot = float(sum(r[2] for r in receta))
    receta = [(r[0], r[1], float(r[2]) / tot) for r in receta if float(r[2]) > 0]

    def _base_dist_rutas(input_ids):
        pb = xf = mp = None
        try:
            for modo, k, w in receta:
                model._set_route_override(modo)
                for c, kk in zip(capas, k0):
                    c.moe_topk = kk if k is None else int(k)
                lb, x, m = base(input_ids)
                p = w * lb.float().exp()
                pb = p if pb is None else pb + p
                xf = w * x if xf is None else xf + w * x
                mp = w * m if mp is None else mp + w * m
        finally:
            model._set_route_override(None)
            for c, kk in zip(capas, k0):
                c.moe_topk = kk
        lb = pb.clamp_min(1e-35).log()
        return lb - lb.logsumexp(dim=-1, keepdim=True), xf, mp

    model._base_dist_v8 = _base_dist_rutas


def _instalar_topks(model, receta):
    """Mezcla de rutas por top-k para un modelo sin Inner3: envuelve su _base_dist_full_v6."""
    capas = list(model.layers)
    k0 = [c.moe_topk for c in capas]
    base = model._base_dist_full_v6
    tot = float(sum(r[1] for r in receta))
    receta = [(r[0], float(r[1]) / tot) for r in receta if float(r[1]) > 0]

    def _base_topks(input_ids):
        pb = xf = mp = None
        try:
            for k, w in receta:
                for c, kk in zip(capas, k0):
                    c.moe_topk = kk if k is None else int(k)
                lb, x, m = base(input_ids)
                p = w * lb.float().exp()
                pb = p if pb is None else pb + p
                xf = w * x if xf is None else xf + w * x
                mp = w * m if mp is None else mp + w * m
        finally:
            for c, kk in zip(capas, k0):
                c.moe_topk = kk
        lb = pb.clamp_min(1e-35).log()
        return lb - lb.logsumexp(dim=-1, keepdim=True), xf, mp

    model._base_dist_full_v6 = _base_topks


def _capas_topk(model):
    return [m for m in model.modules() if isinstance(getattr(m, "moe_topk", None), int) and m is not model]


def _instalar_rutas_marea(model, receta):
    """Modelos con forward(input_ids, route=r): mezcla en probabilidad de varias lecturas completas.

    receta: [[route (0 normal, 1 cambia el último experto por el siguiente, 2 uno más), top_k o None, peso], ...].
    Llama a la lectura de una sola ruta (la clase que hay debajo del lector de rutas, si lo hay) y cambia moe_topk
    de cada capa cuando top_k no es None.
    """
    import math as _m
    mod = sys.modules[type(model).__module__]
    rr = getattr(mod, "RouteReadout", None)
    if rr is not None and isinstance(model, rr):
        una = lambda ids, r: super(rr, model).forward(ids, route=r).logits
    else:
        una = lambda ids, r: type(model).forward(model, ids, route=r).logits
    capas = _capas_topk(model)
    k0 = [c.moe_topk for c in capas]
    tot = float(sum(r[2] for r in receta))
    receta = [(int(r[0]), r[1], float(r[2]) / tot) for r in receta if float(r[2]) > 0]

    def forward(input_ids, labels=None, **kw):
        from transformers.modeling_outputs import CausalLMOutput
        total = None
        try:
            for route, k, w in receta:
                for c, kk in zip(capas, k0):
                    c.moe_topk = kk if k is None else int(k)
                cur = una(input_ids, route).float() + _m.log(w)
                total = cur if total is None else torch.logaddexp(total, cur)
        finally:
            for c, kk in zip(capas, k0):
                c.moe_topk = kk
        return CausalLMOutput(logits=total)

    model.forward = forward


def _load_sub(root, prefix, sub_cfg, dtype):
    """Carga uno de los dos modelos con su propio auto_map (código remoto de su autor)."""
    path = _stage(root, prefix, sub_cfg)
    mod_name, cls_name = sub_cfg["auto_map"]["AutoModelForCausalLM"].split(".")
    spec = importlib.util.spec_from_file_location(f"llull_mezcla_{prefix.strip('_')}_{mod_name}",
                                                  os.path.join(path, mod_name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    model = getattr(mod, cls_name).from_pretrained(path, torch_dtype=dtype)
    model.eval()
    return model


class LlullMezclaForCausalLM(PreTrainedModel):
    config_class = LlullMezclaConfig
    base_model_prefix = "llull_mezcla"

    def __init__(self, config, final=None, prev=None):
        super().__init__(config)
        self.final = final
        self.prev = prev

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        root = _resolve_dir(str(pretrained_model_name_or_path), kwargs)
        config = kwargs.get("config", None)
        if not isinstance(config, LlullMezclaConfig):
            config = LlullMezclaConfig.from_pretrained(root)
        dtype = _dtype(kwargs)
        final = _load_sub(root, config.final_prefix, config.final_config, dtype)
        if config.route_mix:
            if config.route_style == "marea":
                _instalar_rutas_marea(final, config.route_mix)
            else:
                _instalar_rutas(final, config.route_mix)
        prev = None
        if config.alpha > 0.0:
            prev = _load_sub(root, config.prev_prefix, config.prev_config, dtype)
            if config.prev_route_mix:
                if config.route_style == "marea":
                    _instalar_rutas_marea(prev, [[0, r[0], r[1]] for r in config.prev_route_mix])
                else:
                    _instalar_topks(prev, config.prev_route_mix)
        model = cls(config, final, prev)
        model.eval()
        return model

    def mix_logprobs(self, lp_final, lp_prev):
        a = float(self.config.alpha)
        if a <= 0.0 or lp_prev is None:
            return lp_final
        if a >= 1.0:
            return lp_prev
        return torch.logaddexp(lp_final + math.log1p(-a), lp_prev + math.log(a))

    def online_mix(self, input_ids, experts):
        """Mezcla de expertos con reparto fijo (fixed share), causal dentro de cada secuencia.

        experts: (E, B, T, V) log-probabilidades normalizadas. En la posición t los pesos solo
        dependen de los tokens 1..t de la entrada (ya vistos): w se actualiza con p_i(x_t) y
        predice x_{t+1}. Se reinicia a w0 en el primer token y tras cada reset_id (<eos>).
        """
        cfg = self.config
        E, B, T, V = experts.shape
        w0 = torch.tensor(cfg.online_w0[:E], dtype=torch.float64, device=experts.device)
        w0 = w0 / w0.sum()
        # p_i del token que de verdad vino: en la posición t-1 se predijo input_ids[:, t].
        tgt = input_ids[:, 1:].to(experts.device)
        p_obs = experts[:, :, :-1, :].gather(3, tgt[None, :, :, None].expand(E, B, T - 1, 1))[..., 0].double().exp()
        logw = torch.empty(E, B, T, dtype=torch.float64, device=experts.device)
        w = w0[:, None].expand(E, B).clone()
        reset = (input_ids.to(experts.device) == cfg.online_reset_id)
        logw[:, :, 0] = w.log()
        for t in range(1, T):
            w = w * p_obs[:, :, t - 1].clamp_min(1e-300) ** cfg.online_eta
            s = w.sum(0, keepdim=True)
            w = torch.where(s > 0, w / s.clamp_min(1e-300), w0[:, None].expand(E, B))
            w = (1.0 - cfg.online_gamma) * w + cfg.online_gamma * w0[:, None]
            w = torch.where(reset[:, t][None, :], w0[:, None].expand(E, B), w)
            logw[:, :, t] = w.log()
        return torch.logsumexp(experts + logw.float()[..., None], dim=0)

    def forward(self, input_ids, labels=None, **kwargs):
        lp_final = self.final(input_ids=input_ids).logits.float()
        lp_prev = None
        if self.prev is not None and float(self.config.alpha) > 0.0:
            ch = self.config.prev_chunk
            if ch:
                lp_prev = torch.cat([self.prev(input_ids=input_ids[i:i + int(ch)]).logits.float()
                                     for i in range(0, input_ids.size(0), int(ch))])
            else:
                lp_prev = self.prev(input_ids=input_ids).logits.float()
        if self.config.online and lp_prev is not None:
            ex = [lp_final, lp_prev] + [(lp_final / t).log_softmax(-1) for t in self.config.online_temps]
            lp = self.online_mix(input_ids, torch.stack(ex))
        else:
            lp = self.mix_logprobs(lp_final, lp_prev)
        loss = None
        if labels is not None:
            tgt = labels[:, 1:].reshape(-1)
            pred = lp[:, :-1].reshape(-1, lp.size(-1))
            keep = tgt != -100
            loss = -pred[keep].gather(1, tgt[keep].unsqueeze(1)).mean()
        return CausalLMOutput(loss=loss, logits=lp)
