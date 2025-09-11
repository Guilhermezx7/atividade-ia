# -------------------------
# 1. Importações
# -------------------------

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import matplotlib.pyplot as plt

# Explicações teóricas:
# - Classificação supervisionada: algoritmos aprendem a partir de dados rotulados para prever classes futuras.
# - Importância da divisão treino/teste: treino ensina, teste verifica a generalização.
# - Decision Tree: cria regras em árvore.
# - KNN: usa os vizinhos mais próximos.



# -------------------------
# 2. Carregamento do Dataset
# -------------------------

iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target

# Exploração inicial
print(df.head())
print(df.info())
print(df.describe())



# -------------------------
# 3. Pré-processamento
# -------------------------

# O dataset Iris não possui valores nulos.
X = df.drop('target', axis=1)
y = df['target']

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)



# -------------------------
# 4. Modelagem
# -------------------------

# Inicializando os modelos
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'KNN': KNeighborsClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=200)
}
