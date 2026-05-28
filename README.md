# 📊 Métricas de Avaliação de Aprendizado de Máquina

Projeto desenvolvido para calcular as principais métricas de avaliação de modelos de **classificação** em Machine Learning, com base em uma Matriz de Confusão.

---

## 🎯 Métricas Implementadas

| Métrica | Fórmula | Descrição |
|---|---|---|
| **Acurácia** | (VP + VN) / N | Proporção de acertos sobre o total |
| **Sensibilidade** | VP / (VP + FN) | Capacidade de identificar positivos reais |
| **Especificidade** | VN / (VN + FP) | Capacidade de identificar negativos reais |
| **Precisão** | VP / (VP + FP) | Confiança nas predições positivas |
| **F-Score** | (1+β²)·(P·S) / (β²·P + S) | Equilíbrio entre Precisão e Sensibilidade |

Onde:
- **VP** = Verdadeiros Positivos
- **VN** = Verdadeiros Negativos
- **FP** = Falsos Positivos
- **FN** = Falsos Negativos
- **N**  = Total de elementos (VP + VN + FP + FN)

---

## 🗂️ Estrutura do Projeto

```
ml-metricas/
├── src/
│   └── metricas.py       # Classe MatrizConfusao com todas as métricas
├── tests/
│   └── test_metricas.py  # Testes unitários
├── main.py               # Ponto de entrada — executa a demonstração
├── requirements.txt      # Dependências
└── README.md
```

---

## 🚀 Como Executar

### 1. Clone o repositório
```bash
git clone https://github.com/seu-usuario/ml-metricas.git
cd ml-metricas
```

### 2. (Opcional) Crie um ambiente virtual
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Execute o projeto
```bash
python main.py
```

### 4. Execute os testes
```bash
python -m pytest tests/ -v
```

---

## 📋 Exemplo de Saída

```
==================================================
     MATRIZ DE CONFUSÃO
==================================================
                       Previsto +   Previsto -
  Real Positivo          VP=  50       FN=  10
  Real Negativo          FP=   5       VN= 100

  Total de elementos (N) = 165
==================================================
     MÉTRICAS DE AVALIAÇÃO
==================================================
  Acurácia       : 0.9091  (90.91%)
  Sensibilidade  : 0.8333  (83.33%)
  Especificidade : 0.9524  (95.24%)
  Precisão       : 0.9091  (90.91%)
  F1-Score       : 0.8696  (86.96%)
==================================================

📌 F-Score com diferentes valores de Beta:
  F0.5-Score (foco em Precisão)     : 0.8929
  F1-Score   (equilíbrio)           : 0.8696
  F2-Score   (foco em Sensibilidade): 0.8475
```

---

## 🧠 Como Usar a Classe Diretamente

```python
from src.metricas import MatrizConfusao

# Instancie com seus valores
matriz = MatrizConfusao(VP=50, VN=100, FP=5, FN=10)

# Calcule métricas individualmente
print(matriz.acuracia())       # 0.9091
print(matriz.sensibilidade())  # 0.8333
print(matriz.especificidade()) # 0.9524
print(matriz.precisao())       # 0.9091
print(matriz.f_score())        # 0.8696 (F1)
print(matriz.f_score(beta=2))  # F2-Score

# Ou exiba o relatório completo
matriz.relatorio()
```

---

## 🛠️ Tecnologias

- **Python 3.8+**
- **unittest** (testes unitários — nativo do Python)
- **pytest** (runner de testes)

---

## 📚 Referências

- Provost, F., & Fawcett, T. (2013). *Data Science for Business*
- Powers, D. M. W. (2011). Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness & Correlation.
