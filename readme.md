<div align="center">

  <h1>🛡️ Detecção de Fraudes em Cartões de Crédito (Machine Learning)</h1>
  <p><strong>Análise de dados altamente desbalanceados comparando Regressão Logística, Random Forest e XGBoost, com ajuste de limiar e interpretabilidade via SHAP.</strong></p>

  <!-- Badges -->
  <p>
    <img src="https://img.shields.io/badge/Status-Em%20Desenvolvimento-0369A1?style=for-the-badge" alt="Status"/>
    <img src="https://img.shields.io/badge/Python-3.10+-1D4ED8?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
    <img src="https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-1E3A8A?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn"/>
    <img src="https://img.shields.io/badge/XGBoost-Gradient%20Boosting-0F172A?style=for-the-badge" alt="XGBoost"/>
    <img src="https://img.shields.io/badge/Explainability-SHAP-0284C7?style=for-the-badge" alt="SHAP"/>
  </p>

</div>

---

## 📌 Sobre o Projeto

Este projeto explora o problema clássico de **detecção de fraudes em transações financeiras** utilizando o dataset público de cartões de crédito (`creditcard.csv`), composto por **284.807 transações**, das quais apenas **0,17%** correspondem a fraudes reais.

Em cenários de desbalanceamento extremo como este, um modelo ingênuo que classifique todas as operações como legítimas atinge quase **100% de acurácia**, mas falha completamente no objetivo de negócio. Por isso, a avaliação foi orientada por métricas sensíveis à classe minoritária:
- **Precisão (*Precision*):** Proporção de alertas disparados que realmente eram fraudes (controle de falsos positivos).
- **Revocação (*Recall*):** Proporção de fraudes reais que o modelo conseguiu capturar.
- **F1-Score & ROC-AUC:** Equilíbrio entre precisão e recall e capacidade geral de separação entre classes.

---

## ⚙️ Engenharia de Dados & Pipeline de Modelagem

1. **Divisão Estratificada (`train_test_split`):** Separação de 70% para treino e 30% para teste utilizando `stratify=y` para preservar a proporção exata de 0,17% de fraudes em ambos os conjuntos.
2. **Engenharia de Atributos (*Feature Engineering*):**
   - Criação da variável `amount_log` via transformação logarítmica (`np.log1p(Amount)`) para suavizar a assimetria dos valores financeiros.
   - Padronização de escala (`StandardScaler`) na coluna `Amount` gerando `Amount_Scaled`, ajustada **exclusivamente** nos dados de treino (`fit_transform`) e aplicada no teste (`transform`) para evitar vazamento de dados (*data leakage*).
3. **Tratamento de Desbalanceamento sem Dados Sintéticos:**
   - **Regressão Logística:** Modelo *baseline* com limiar padrão (`0.50`).
   - **Random Forest:** Configurado com `class_weight="balanced"` e limiar ajustado para `0.30`.
   - **XGBoost (`Pipeline`):** Estruturado em `Pipeline` do Scikit-Learn com `scale_pos_weight` calculado pela razão entre transações legítimas e fraudulentas no treino, também avaliado com *threshold* `0.30`.
   - *Nota:* Nesta versão, técnicas como SMOTE e otimização automática de hiperparâmetros foram intencionalmente omitidas para manter o fluxo enxuto e fácil de depurar.

---

## 📊 Resultados Obtidos (Conjunto de Teste)

Desempenho registrado especificamente para a **classe fraude (`Class = 1`)**:

| Modelo | Threshold | Precisão | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | `0.50` | **0,86** | 0,68 | **0,76** | `0.9308` |
| **XGBoost (`scale_pos_weight`)** | `0.30` | 0,23 | **0,86** | 0,36 | **`0.9720`** |
| **Random Forest (`balanced`)** | `0.30` | *Pendente* | *Pendente* | *Pendente* | *Pendente* |

### 🔍 Análise do Trade-off (Precisão vs. Recall)
- **Regressão Logística:** Apresentou excelente precisão (`0,86`), gerando poucos alarmes falsos, mas deixou escapar 32% das fraudes reais (`recall = 0,68`).
- **XGBoost:** Elevou o **ROC-AUC para `0.9720`** e capturou **86% das fraudes** (`recall = 0,86`). Em contrapartida, a combinação do peso de classe (`scale_pos_weight`) com a redução do limiar de decisão para `0.30` reduziu a precisão para `0,23`, aumentando o volume de falsos positivos:

```python
# Ajuste de limiar para priorizar a captura de fraudes (maior Recall)
y_pred_xgb = (y_probs_xgb >= 0.30).astype(int)
```

🧠 Importância de Variáveis & Interpretabilidade (SHAP)

    Feature Importance (Random Forest): A importância nativa baseada em árvores apontou como principais variáveis discriminantes as componentes PCA V14, V12, V4, V10, V17, V11, V16, V7, V3 e V2.

    SHAP (TreeExplainer): O código prepara o cálculo de valores SHAP sobre uma amostra estratificada de 100 transações (x_test.sample(100)) para explicar o impacto marginal de cada variável nas previsões individuais.

    Status de Execução: A execução anterior foi interrompida antes da renderização do gráfico shap.summary_plot. Assim, o ranking listado acima reflete a importância nativa da Random Forest (e não valores SHAP concluídos). Lembrando que o SHAP explica a contribuição estatística das variáveis para o modelo, sem implicar relação de causalidade.

🛠️ Tecnologias Utilizadas

    Linguagem: Python

    Manipulação de Dados: Pandas, NumPy

    Machine Learning & Métricas: Scikit-Learn (StandardScaler, LogisticRegression, RandomForestClassifier, Pipeline, roc_auc_score, precision_recall_curve) e XGBoost

    Explicabilidade & Visualização: SHAP (TreeExplainer) e Matplotlib

🚀 Como Executar o Projeto
1. Pré-requisitos

    Python 3.10 ou superior instalado.

    Conexão com a internet (o dataset é carregado diretamente via URL oficial do TensorFlow Datasets).

2. Passo a Passo

    Clone o repositório:
    Bash

    git clone [https://github.com/angelogoncalves12/credit-card-fraud-detection-ml.git](https://github.com/angelogoncalves12/credit-card-fraud-detection-ml.git)
    cd credit-card-fraud-detection-ml

    Instale as dependências:
    Bash

    pip install pandas numpy matplotlib scikit-learn xgboost shap

    Execute o script de treinamento e avaliação:
    Bash

    python fraud_detection.py
    # (substitua pelo nome do seu arquivo .py, caso seja diferente)

🔮 Próximos Passos

    [ ] Registrar as métricas completas da Random Forest na tabela comparativa.

    [ ] Concluir a renderização e análise visual do shap.summary_plot.

    [ ] Testar curvas de calibração de threshold para equilibrar o F1-Score do XGBoost sem sacrificar o Recall.

👨‍💻 Autor

Desenvolvido por Angelo Gonçalves (@clangsdev).

    🐙 GitHub: @angelogoncalves12

    💼 LinkedIn: Angelo Gonçalves

    📸 Instagram: @clangsdev
