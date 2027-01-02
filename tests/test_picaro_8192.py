"""Pruebas sintéticas del lector de Pícaro. No requieren datos, red ni GPU."""
import shutil
import tempfile
import unittest
from pathlib import Path

from experimentos.picaro_8192 import exportar

try:
    import torch
    from transformers import AutoModelForCausalLM
except ImportError as exc:
    raise unittest.SkipTest("Las pruebas de Pícaro requieren torch y transformers") from exc

from experimentos.picaro_8192.modeling_golfo_frontier import (
    GolfoFrontierConfig, GolfoFrontierLM, _tiled_logps,
)


def modelo(ventana=64):
    torch.manual_seed(101)
    net = GolfoFrontierLM(GolfoFrontierConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=2,
        intermediate_size=128, head_dim=16, num_kv_heads=2,
        pointer=16, pointer_null_key=True, pointer_suffix_feats=True,
        suffix_branch=True, unet_skips=True, pairs=256, pair_dim=16,
        dual_bigrams=True, dual_pair_p1=251, dual_pair_p2=241, lag2=True,
        canon_conv=True, ffn_act="xielu", intra_doc_mask=True,
        value_residual=True, z_loss_weight=1e-4, logit_calib=True,
        max_position_embeddings=900, attention_window=ventana,
    )).requires_grad_(False).eval()
    net.suffix_gate.copy_(torch.tensor([.63, -.31]))
    net.gate.weight.normal_(0, .04)
    net.lag.fill_(.32)
    net.lag2.fill_(-.12)
    net.calib_a.fill_(.3)
    return net


def ejemplos():
    torch.manual_seed(102)
    ids = torch.randint(2, 26, (2, 665))
    ids[:, 0] = 1
    ids[0, 10:40] = 3
    ids[1, 30:180] = torch.arange(150) % 12 + 4
    ids[0, 80:82] = 1
    ids[0, 305] = 1
    ids[1, 310:315] = 1
    ids[:, 224:274] = ids[:, 155:205]
    ids[1, 386:410] = ids[1, 326:350]
    return ids


def cerca(a, b, atol=2e-5):
    torch.testing.assert_close(a, b, atol=atol, rtol=3e-6)


def distribucion_densa(net, x):
    logits, copia, puerta, nula, (pesos, continuaciones) = net.distributions(x)
    a, b, c = puerta.split(1, dim=-1)
    probs = (a + b * nula.unsqueeze(-1)) * logits.softmax(-1)
    probs.scatter_add_(-1, x[:, None, :].expand_as(copia), b * copia)
    probs.scatter_add_(-1, continuaciones[:, None, :].expand_as(pesos), c * pesos)
    return probs.clamp_min(1e-30).log()


class LectorPicaro(unittest.TestCase):
    def setUp(self):
        hilos = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, hilos)
        torch.set_num_threads(1)
        estado = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, estado)

    def test_lectura_por_grupos_equivale_a_densa(self):
        net, ids = modelo(), ejemplos()
        for largo in (1, 2, 3, 4, 50, 257, 665):
            x = ids[:, :largo]
            for memoria in (0, 64):
                net.config.copy_window = memoria
                densa = distribucion_densa(net, x)
                obtenido = _tiled_logps(net, x, tile=53)
                cerca(obtenido, densa)
                cerca(obtenido.exp().sum(-1), torch.ones_like(x).float(), atol=2e-6)
                self.assertTrue(torch.isfinite(obtenido).all())

    def test_el_futuro_no_modifica_el_prefijo(self):
        net, ids = modelo(), ejemplos()
        z = net(ids).logits
        for i in (31, 63, 64, 65, 123, 254, 255, 256, 257, 319, 511, 601, 664):
            otros = ids.clone()
            otros[:, i:] = torch.randint(1, 128, otros[:, i:].shape)
            cerca(z[:, :i], net(otros).logits[:, :i])
            cerca(z[:, :i], net(ids[:, :i]).logits)

    def test_aislamiento_de_documentos_y_ejemplos(self):
        net, ids = modelo(), ejemplos()
        ids[:, 289] = 1
        z = net(ids).logits
        otros = ids.clone()
        otros[:, :289] = torch.randint(2, 124, otros[:, :289].shape)
        cerca(z[:, 289:], net(otros).logits[:, 289:])
        for j in range(len(ids)):
            cerca(z[j:j+1], net(ids[j:j+1]).logits)
            cerca(z[j:j+1, 289:], net(ids[j:j+1, 289:]).logits)

    def test_atencion_local_igual_a_mascara_densa(self):
        net, ids = modelo(), ejemplos()
        grupos = net.features(ids)[0]
        # Se conserva la máscara de banda y se evalúa una sola llamada SDPA por capa.
        for capa in net.layers:
            capa.attention_window = ids.size(1) + 1
        cerca(grupos, net.features(ids)[0])

    def test_la_copia_alcanza_mas_alla_de_la_banda(self):
        net = modelo(ventana=32)
        ids = ejemplos()[0:1, 90:305].clone()
        ids[:, 0] = 1
        ids[:, 6:11] = torch.tensor([97, 98, 99, 100, 121])
        ids[:, -4:] = ids[:, 6:10]
        amplia = net(ids).logits.exp()[0, -1, 121]
        net.config.copy_window = 32
        limitada = net(ids).logits.exp()[0, -1, 121]
        self.assertGreater(float(amplia), float(limitada) * 2)

    def test_exportacion_hugging_face(self):
        net, ids = modelo(), ejemplos()
        net.config.auto_map = dict(AutoConfig="modeling_golfo_frontier.GolfoFrontierConfig",
                                   AutoModelForCausalLM="modeling_golfo_frontier.GolfoFrontierLM")
        with tempfile.TemporaryDirectory(prefix="picaro_sintetico_") as folder:
            net.save_pretrained(folder)
            shutil.copyfile(exportar.AQUI / exportar.MODULO, Path(folder) / exportar.MODULO)
            hf = AutoModelForCausalLM.from_pretrained(
                folder, local_files_only=True, trust_remote_code=True,
            ).eval().requires_grad_(False)
            cerca(hf(ids).logits, net(ids).logits)
            cerca(hf(ids[:, :50]).logits, net(ids[:, :50]).logits)
            cerca(hf(ids, labels=ids).loss, net(ids, labels=ids).loss)
            with self.assertRaises(ValueError):
                hf(torch.ones((1, 901), dtype=torch.long))

    def test_rechaza_configuracion_desconocida(self):
        with self.assertRaises(ValueError):
            exportar.configuracion({"max_position_embeddings": 1000})


if __name__ == "__main__":
    unittest.main()
