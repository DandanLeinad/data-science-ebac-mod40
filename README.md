# Módulo 40 - Car Purchase Prediction SVM vs XGBoost Comparison

**EBAC Data Science - Módulo 40** | Exercício prático de classificação binária

---

## 📋 Sobre o Projeto

Comparação de modelos para prever propensão a compra de carros usando a base `CARRO_CLIENTES.csv` (1.000 clientes, 3 features preditivas + target).

**Dataset:** Idade, Salário Anual, Gênero → Target: Comprou (1) / Não Comprou (0)

---

## 🔧 Pipeline Executado

| Etapa | Descrição |
|-------|-----------|
| 1. Limpeza | Remoção `User ID`, verificação nulos (0) |
| 2. Encoding | `LabelEncoder` em `Gender` (Male=1, Female=0) |
| 3. Correlação | `Age` (0.62), `AnnualSalary` (0.36), `Gender` (-0.05) |
| 4. Split | 80/20 estratificado (`stratify=y`, random_state=42) |
| 5. Scaling | `StandardScaler` (fit treino, transform treino+teste) |
| 6. Modelagem | SVM Linear, SVM Poly, XGBoost (MOD39) |

---

## 📊 Resultados Finais

| Modelo | Accuracy | Precision (1) | Recall (1) | F1-Score (1) |
|--------|----------|---------------|------------|--------------|
| **XGBoost** | **92.5%** | **0.89** | **0.93** | **0.91** |
| **SVM Poly (deg=3)** | **87.5%** | 0.87 | 0.81 | 0.84 |
| **SVM Linear** | 84.5% | 0.83 | 0.78 | 0.80 |
| **SVM Poly "Otimizado"** | 72.0% | 0.72 | 0.49 | 0.58 |

---

## 🏆 Conclusão

> **XGBoost é o vencedor claro** para este problema:
>
> - **+5 pp accuracy** vs melhor SVM
> - **+12 pp recall** na classe compradores (negócio: menos oportunidades perdidas)
> - Pipeline mais simples (sem scaling, encoding nativo)
> - Feature importance: `Age > AnnualSalary >> Gender`

**SVM Poly (defaults)** é 2º lugar aceitável. **Otimização manual sem CV piora performance** (72% accuracy).

---

## 📁 Arquivos

- `MOD40_EXERCICIO.ipynb` — Notebook completo (SVM Linear + Poly)
- `MOD39_EXERCICIO.ipynb` — Notebook XGBoost (atividade anterior)
- `CARRO_CLIENTES.csv` — Dataset original

---

## 🚀 Como Executar

```bash
# Instalar dependências
pip install pandas numpy scikit-learn xgboost matplotlib seaborn

# Abrir notebook
jupyter notebook MOD40_EXERCICIO.ipynb
```

---

## 🛠 Tech Stack

- Python 3.10+
- scikit-learn (SVM, preprocessing, metrics)
- XGBoost
- pandas, numpy
- matplotlib, seaborn
