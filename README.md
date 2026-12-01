# Classificação da Qualidade de Vinhos

Projeto de Machine Learning que utiliza características físico-químicas de vinhos para prever sua qualidade, comparando diferentes algoritmos de classificação.

## Sobre o projeto

O objetivo é treinar e avaliar modelos capazes de classificar a qualidade de vinhos a partir de atributos como acidez, açúcar residual, teor alcoólico e densidade.

O pipeline implementado:
- Carrega a base `winequality-combined.csv`;
- Codifica o tipo de vinho (`type`);
- Separa os atributos de entrada da variável-alvo `quality`;
- Divide os dados em treino e teste, preservando a distribuição das classes;
- Padroniza os atributos com `StandardScaler`;
- Utiliza SMOTE para balancear as classes do conjunto de treinamento;
- Compara **Random Forest**, **Regressão Logística** e **SVM**;
- Aplica `GridSearchCV` para buscar combinações de hiperparâmetros;
- Avalia os modelos com acurácia, F1-Score Macro, matriz de confusão e relatório de classificação;
- Salva o modelo selecionado, o scaler e o encoder para reutilização;
- Executa uma demonstração de previsão para um novo registro de vinho.

## Base de dados

O arquivo `winequality-combined.csv` reúne registros de vinhos e seus atributos físico-químicos, incluindo acidez fixa e volátil, ácido cítrico, açúcar residual, cloretos, dióxido de enxofre, densidade, pH, sulfatos, teor alcoólico e tipo de vinho.

A variável-alvo é `quality`, que representa a classe de qualidade presente na base.

## Modelos avaliados

- **Random Forest:** combinação de árvores de decisão;
- **Regressão Logística:** modelo de classificação baseado em uma função logística;
- **SVM:** algoritmo que busca separar as classes por meio de hiperplanos.

A seleção do modelo vencedor no script é feita pela maior acurácia no conjunto de teste.

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Joblib

## Como executar

```bash
git clone https://github.com/aguustinn/WineQuality.git
cd WineQuality
pip install -r requirements.txt
python winequality.py
```

Certifique-se de que `winequality-combined.csv` esteja no mesmo diretório do script.

## Arquivos gerados

- `melhor_modelo.pkl`: classificador selecionado;
- `scaler.pkl`: padronizador dos atributos;
- `encoder.pkl`: codificador do tipo de vinho.

## Objetivo

O projeto demonstra etapas comuns de um fluxo de Machine Learning: preparação de dados, balanceamento de classes, otimização de hiperparâmetros, comparação de modelos e utilização do modelo treinado para realizar novas previsões.
