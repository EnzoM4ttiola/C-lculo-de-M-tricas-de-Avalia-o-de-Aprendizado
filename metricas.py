"""
Módulo de Cálculo de Métricas de Avaliação de Classificação
============================================================
Métricas implementadas:
    - Acurácia
    - Sensibilidade (Recall)
    - Especificidade
    - Precisão
    - F-Score (F1)
"""


class MatrizConfusao:
    """
    Representa uma Matriz de Confusão e calcula as métricas de avaliação.

    Parâmetros:
        VP (int): Verdadeiros Positivos
        VN (int): Verdadeiros Negativos
        FP (int): Falsos Positivos
        FN (int): Falsos Negativos
    """

    def __init__(self, VP: int, VN: int, FP: int, FN: int):
        if any(v < 0 for v in [VP, VN, FP, FN]):
            raise ValueError("Os valores da matriz não podem ser negativos.")
        self.VP = VP
        self.VN = VN
        self.FP = FP
        self.FN = FN
        self.N = VP + VN + FP + FN

    # ------------------------------------------------------------------
    # Métricas
    # ------------------------------------------------------------------

    def acuracia(self) -> float:
        """
        Acurácia = (VP + VN) / N
        Proporção de predições corretas sobre o total.
        """
        if self.N == 0:
            return 0.0
        return (self.VP + self.VN) / self.N

    def sensibilidade(self) -> float:
        """
        Sensibilidade (Recall) = VP / (VP + FN)
        De todos os positivos reais, quantos foram identificados corretamente?
        """
        denominador = self.VP + self.FN
        if denominador == 0:
            return 0.0
        return self.VP / denominador

    def especificidade(self) -> float:
        """
        Especificidade = VN / (VN + FP)
        De todos os negativos reais, quantos foram identificados corretamente?
        """
        denominador = self.VN + self.FP
        if denominador == 0:
            return 0.0
        return self.VN / denominador

    def precisao(self) -> float:
        """
        Precisão = VP / (VP + FP)
        De tudo que o modelo classificou como positivo, quanto estava certo?
        """
        denominador = self.VP + self.FP
        if denominador == 0:
            return 0.0
        return self.VP / denominador

    def f_score(self, beta: float = 1.0) -> float:
        """
        F-Score = (1 + β²) * (P * S) / (β² * P + S)
        Média harmônica ponderada entre Precisão e Sensibilidade.

        Parâmetros:
            beta (float): Peso da Sensibilidade em relação à Precisão.
                          beta=1 → F1-Score (padrão)
                          beta=2 → maior peso para Sensibilidade
                          beta=0.5 → maior peso para Precisão
        """
        P = self.precisao()
        S = self.sensibilidade()
        denominador = (beta ** 2) * P + S
        if denominador == 0:
            return 0.0
        return (1 + beta ** 2) * (P * S) / denominador

    # ------------------------------------------------------------------
    # Relatório
    # ------------------------------------------------------------------

    def relatorio(self) -> None:
        """Exibe todas as métricas formatadas no console."""
        print("=" * 50)
        print("     MATRIZ DE CONFUSÃO")
        print("=" * 50)
        print(f"  {'':20} Previsto +   Previsto -")
        print(f"  {'Real Positivo':20}   VP={self.VP:>5}       FN={self.FN:>5}")
        print(f"  {'Real Negativo':20}   FP={self.FP:>5}       VN={self.VN:>5}")
        print(f"\n  Total de elementos (N) = {self.N}")
        print("=" * 50)
        print("     MÉTRICAS DE AVALIAÇÃO")
        print("=" * 50)
        print(f"  Acurácia       : {self.acuracia():.4f}  ({self.acuracia()*100:.2f}%)")
        print(f"  Sensibilidade  : {self.sensibilidade():.4f}  ({self.sensibilidade()*100:.2f}%)")
        print(f"  Especificidade : {self.especificidade():.4f}  ({self.especificidade()*100:.2f}%)")
        print(f"  Precisão       : {self.precisao():.4f}  ({self.precisao()*100:.2f}%)")
        print(f"  F1-Score       : {self.f_score():.4f}  ({self.f_score()*100:.2f}%)")
        print("=" * 50)
