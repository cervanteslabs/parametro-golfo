"""Pruebas de metricas.py con muestras sintéticas en el formato de lm-eval 0.4.13."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SELECCION = Path(__file__).resolve().parents[1] / "evals/iberobench/seleccion"

with patch.object(sys, "path", [str(SELECCION), *sys.path]):
    import metricas


def opcion_multiple(doc_id, conts, lls, target):
    return {
        "doc_id": doc_id, "target": target,
        "arguments": {f"gen_args_{j}": {"arg_0": "ctx", "arg_1": c} for j, c in enumerate(conts)},
        "filtered_resps": [[str(ll), "False"] for ll in lls],
    }


class TestMetricas(unittest.TestCase):
    def escribir(self, nombre, filas):
        ruta = Path(self.tmp.name) / nombre
        ruta.write_text("".join(json.dumps(f) + "\n" for f in filas), encoding="utf-8")
        return ruta

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_acc_y_acc_char_discrepan_con_opciones_de_distinta_longitud(self):
        # La opción larga pierde en log-prob total pero gana por carácter.
        ruta = self.escribir("samples_xnli_ca_2026.jsonl", [
            opcion_multiple(0, [" ab", " abcdefgh"], [-3.0, -6.0], "1"),
            opcion_multiple(1, [" sí", " no"], [-1.0, -2.0], " sí"),
        ])
        m = metricas.por_fichero(ruta)
        self.assertEqual(m["tarea"], "xnli_ca")
        self.assertEqual(m["acc_items"], [0, 1])
        self.assertEqual(m["acc_char_items"], [1, 1])
        self.assertEqual(m["azar"], 0.5)
        bpb0 = 6.0 / (math.log(2) * len(" abcdefgh".encode()))
        bpb1 = 1.0 / (math.log(2) * len(" sí".encode()))
        self.assertAlmostEqual(m["bpb_ok"], (bpb0 + bpb1) / 2)

    def test_lambada_acierta_solo_si_la_continuacion_es_greedy(self):
        ruta = self.escribir("samples_lambada_openai_mt_es_2026.jsonl", [
            {"doc_id": 0, "target": " casa", "arguments": {"gen_args_0": {"arg_0": "ctx", "arg_1": " casa"}},
             "filtered_resps": [["-2.0", "True"]]},
            {"doc_id": 1, "target": " perro", "arguments": {"gen_args_0": {"arg_0": "ctx", "arg_1": " perro"}},
             "filtered_resps": [["-9.0", "False"]]},
        ])
        m = metricas.por_fichero(ruta)
        self.assertEqual(m["acc_items"], [1, 0])
        self.assertEqual(m["azar"], 0.0)

    def test_rechaza_objetivo_que_no_es_una_opcion(self):
        ruta = self.escribir("samples_copa_es_2026.jsonl", [
            opcion_multiple(0, [" lluvia", " sol"], [-1.0, -2.0], " nieve"),
        ])
        with self.assertRaises(ValueError):
            metricas.por_fichero(ruta)


if __name__ == "__main__":
    unittest.main()
