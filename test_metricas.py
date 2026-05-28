"""
tests/test_metricas.py — Testes Unitários
==========================================
Testa todas as métricas da classe MatrizConfusao.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import unittest
from src.metricas import MatrizConfusao


class TestMatrizConfusao(unittest.TestCase):

    def setUp(self):
        """Matriz usada em todos os testes: VP=50, VN=100, FP=5, FN=10"""
        self.m = MatrizConfusao(VP=50, VN=100, FP=5, FN=10)

    # ------------------------------------------------------------------
    def test_total_elementos(self):
        self.assertEqual(self.m.N, 165)

    def test_acuracia(self):
        # (50+100) / 165 ≈ 0.9091
        self.assertAlmostEqual(self.m.acuracia(), 150 / 165, places=4)

    def test_sensibilidade(self):
        # 50 / (50+10) ≈ 0.8333
        self.assertAlmostEqual(self.m.sensibilidade(), 50 / 60, places=4)

    def test_especificidade(self):
        # 100 / (100+5) ≈ 0.9524
        self.assertAlmostEqual(self.m.especificidade(), 100 / 105, places=4)

    def test_precisao(self):
        # 50 / (50+5) ≈ 0.9091
        self.assertAlmostEqual(self.m.precisao(), 50 / 55, places=4)

    def test_f1_score(self):
        P = 50 / 55
        S = 50 / 60
        esperado = 2 * (P * S) / (P + S)
        self.assertAlmostEqual(self.m.f_score(beta=1.0), esperado, places=4)

    def test_valores_negativos_raise(self):
        with self.assertRaises(ValueError):
            MatrizConfusao(VP=-1, VN=10, FP=2, FN=3)

    def test_denominador_zero_retorna_zero(self):
        m = MatrizConfusao(VP=0, VN=0, FP=0, FN=0)
        self.assertEqual(m.acuracia(), 0.0)
        self.assertEqual(m.sensibilidade(), 0.0)
        self.assertEqual(m.especificidade(), 0.0)
        self.assertEqual(m.precisao(), 0.0)
        self.assertEqual(m.f_score(), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
