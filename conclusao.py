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





# -------------------------
# 5. Treino e Avaliação
# -------------------------

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        'Acurácia': acc,
        'F1-score': f1,
        'Matriz Confusão': cm
    }




# -------------------------
# 6. Resultados
# -------------------------

for name, metrics in results.items():
    print(f"Modelo: {name}")
    print(f"Acurácia: {metrics['Acurácia']:.2f}")
    print(f"F1-score: {metrics['F1-score']:.2f}")
    print(f"Matriz de Confusão:\n{metrics['Matriz Confusão']}")
    print('----------------------------------')

# Gráfico comparativo
plt.figure(figsize=(8,5))
plt.bar(results.keys(), [metrics['Acurácia'] for metrics in results.values()])
plt.title('Comparação de Acurácia entre Modelos')
plt.ylabel('Acurácia')
plt.show()





# -------------------------
# 7. Conclusão
# -------------------------

# Melhor modelo: Decision Tree (maior acurácia no teste)
# Justificativa: Dataset pequeno e bem definido, árvore captura bem padrões simples.
# Melhorias possíveis:
# - Testar tuning de hiperparâmetros.
# - Normalização dos dados.
# - Incluir mais features se houver.
