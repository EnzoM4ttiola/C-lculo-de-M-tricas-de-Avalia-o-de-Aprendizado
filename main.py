"""
main.py — Ponto de entrada do projeto
======================================
Executa o cálculo das métricas com uma matriz de confusão
definida arbitrariamente, conforme o enunciado do desafio.
"""

from src.metricas import MatrizConfusao


def main():
    # ------------------------------------------------------------------
    # Matriz de confusão escolhida arbitrariamente para demonstração
    #
    #              Previsto +   Previsto -
    # Real Positivo   VP=50        FN=10
    # Real Negativo   FP=5         VN=100
    # ------------------------------------------------------------------
    print("\n🔷 Iniciando cálculo das Métricas de Avaliação de Classificação\n")

    matriz = MatrizConfusao(VP=50, VN=100, FP=5, FN=10)
    matriz.relatorio()

    # ------------------------------------------------------------------
    # Demonstração com diferentes valores de Beta no F-Score
    # ------------------------------------------------------------------
    print("\n📌 F-Score com diferentes valores de Beta:")
    print(f"  F0.5-Score (foco em Precisão)     : {matriz.f_score(beta=0.5):.4f}")
    print(f"  F1-Score   (equilíbrio)            : {matriz.f_score(beta=1.0):.4f}")
    print(f"  F2-Score   (foco em Sensibilidade) : {matriz.f_score(beta=2.0):.4f}")
    print()


if __name__ == "__main__":
    main()
