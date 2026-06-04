import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report
)
from imblearn.over_sampling import SMOTE
import joblib
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("PIPELINE DE TREINAMENTO DO CLASSIFICADOR DE QUALIDADE DE VINHOS")
print("=" * 70)

print("\n[1] Carregando base de dados...")
df = pd.read_csv('winequality-combined.csv')

print(f"Total de registros: {len(df)}")
print(f"Total de atributos: {len(df.columns)}")

print("\n[2] Pré-processamento dos dados...")

le = LabelEncoder()
df['type'] = le.fit_transform(df['type'])

X = df.drop('quality', axis=1)
y = df['quality']

print(f"Atributo alvo: quality")
print(f"Classes encontradas: {sorted(y.unique())}")

print("\n[3] Divisão entre treino e teste...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Treinamento: {len(X_train)} amostras")
print(f"Teste: {len(X_test)} amostras")

print("\n[4] Normalização dos dados...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Normalização concluída.")

print("\n[5] Balanceamento dos dados utilizando SMOTE...")

print("\nDistribuição ANTES do balanceamento:")
print(y_train.value_counts().sort_index())

smote = SMOTE(
    random_state=42,
    k_neighbors=2
)

X_train_scaled, y_train = smote.fit_resample(
    X_train_scaled,
    y_train
)

print("\nDistribuição APÓS o balanceamento:")
print(pd.Series(y_train).value_counts().sort_index())

print("\n[6] Treinamento e Hiperparametrização dos modelos...")

modelos = {
    'RandomForest': (
        RandomForestClassifier(
            random_state=42,
            class_weight='balanced'
        ),
        {
            'n_estimators': [50, 100],
            'max_depth': [None, 10]
        }
    ),

    'LogisticRegression': (
        LogisticRegression(
            random_state=42,
            max_iter=2000,
            class_weight='balanced'
        ),
        {
            'C': [0.1, 1.0, 10.0]
        }
    ),

    'SVM': (
        SVC(
            random_state=42,
            class_weight='balanced'
        ),
        {
            'C': [0.1, 1.0, 10.0],
            'kernel': ['rbf']
        }
    )
}

resultados = {}
melhores_modelos = {}

for nome, (modelo, parametros) in modelos.items():

    print(f"\nTreinando {nome}...")

    grid = GridSearchCV(
        estimator=modelo,
        param_grid=parametros,
        cv=3,
        scoring='accuracy',
        n_jobs=-1
    )

    grid.fit(X_train_scaled, y_train)

    melhor_modelo = grid.best_estimator_

    y_pred = melhor_modelo.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    resultados[nome] = {
        'acc': acc,
        'f1': f1,
        'pred': y_pred
    }

    melhores_modelos[nome] = melhor_modelo

    print(f"Melhores parâmetros: {grid.best_params_}")
    print(f"Acurácia: {acc*100:.2f}%")
    print(f"F1-Score: {f1:.4f}")

print("\n")
print("=" * 70)
print("COMPARAÇÃO ENTRE OS METAESTIMADORES")
print("=" * 70)

for nome, metricas in resultados.items():
    print(
        f"{nome:20} | "
        f"Acurácia: {metricas['acc']*100:.2f}% | "
        f"F1-Score: {metricas['f1']:.4f}"
    )

# Seleciona o melhor modelo
melhor_nome = max(resultados, key=lambda k: resultados[k]['acc'])

melhor_acc = resultados[melhor_nome]['acc']
melhor_f1 = resultados[melhor_nome]['f1']
melhor_pred = resultados[melhor_nome]['pred']

modelo_vencedor = melhores_modelos[melhor_nome]

print("\n")
print("=" * 70)
print("🏆 MELHOR METAESTIMADOR ENCONTRADO")
print("=" * 70)
print(f"Algoritmo Selecionado : {melhor_nome}")
print(f"Acurácia Global       : {melhor_acc*100:.2f}%")
print(f"F1-Score Macro        : {melhor_f1:.4f}")
print("=" * 70)

print("\n[7] Avaliação por classes (Matriz de Confusão)")

matriz_conf = confusion_matrix(y_test, melhor_pred)

classes = sorted(y_test.unique())

print("\nAcurácia por Classe:")

for i, cls in enumerate(classes):

    total_real = matriz_conf[i, :].sum()
    acertos = matriz_conf[i, i]

    if total_real > 0:

        acuracia_classe = (acertos / total_real) * 100

        print(
            f"Classe {cls} "
            f"-> {acertos}/{total_real} acertos "
            f"({acuracia_classe:.2f}%)"
        )

print("\n")
print("=" * 70)
print("RELATÓRIO DE CLASSIFICAÇÃO")
print("=" * 70)

print(classification_report(y_test, melhor_pred))

print("\n[8] Salvando artefatos do modelo...")

joblib.dump(modelo_vencedor, 'melhor_modelo.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le, 'encoder.pkl')

print("Modelo salvo: melhor_modelo.pkl")
print("Scaler salvo: scaler.pkl")
print("Encoder salvo: encoder.pkl")

print("\n[9] Demonstração do módulo de inferência")

amostra = {
    'fixed acidity': 7.4,
    'volatile acidity': 0.7,
    'citric acid': 0.0,
    'residual sugar': 1.9,
    'chlorides': 0.076,
    'free sulfur dioxide': 11.0,
    'total sulfur dioxide': 34.0,
    'density': 0.9978,
    'pH': 3.51,
    'sulphates': 0.56,
    'alcohol': 9.4,
    'type': 'red'
}

print("\nNovo vinho submetido ao modelo:")
print(amostra)

df_inf = pd.DataFrame([amostra])

encoder = joblib.load('encoder.pkl')

df_inf['type'] = encoder.transform(df_inf['type'])

df_inf = df_inf[X.columns]

scaler_carregado = joblib.load('scaler.pkl')

X_inf = scaler_carregado.transform(df_inf)

modelo_carregado = joblib.load('melhor_modelo.pkl')

predicao = modelo_carregado.predict(X_inf)[0]

print("\nRESULTADO DA INFERÊNCIA")
print("-" * 40)
print(f"Qualidade prevista do vinho: {predicao}")
print("-" * 40)

print("\nPipeline concluído com sucesso!")