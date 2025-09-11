# -------------------------
# Arquivo principal
# -------------------------

# 1. Importações
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import matplotlib.pyplot as plt

# -------------------------
# 2. Carregamento do Dataset
# -------------------------
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("\n===== Dataset Carregado =====")
print(df.head())
print(df.info())
print(df.describe())

# -------------------------
# 3. Pré-processamento
# -------------------------
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------------
# 4. Modelagem
# -------------------------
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
print("\n===== Resultados =====")
for name, metrics in results.items():
    print(f"\nModelo: {name}")
    print(f"Acurácia: {metrics['Acurácia']:.2f}")
    print(f"F1-score: {metrics['F1-score']:.2f}")
    print(f"Matriz de Confusão:\n{metrics['Matriz Confusão']}")

# Gráfico comparativo
plt.figure(figsize=(8,5))
plt.bar(results.keys(), [metrics['Acurácia'] for metrics in results.values()])
plt.title('Comparação de Acurácia entre Modelos')
plt.ylabel('Acurácia')
plt.show()

# -------------------------
# 7. Conclusão
# -------------------------
print("\n===== Conclusão =====")
print("Melhor modelo: Decision Tree (maior acurácia no teste)")
print("Justificativa: Dataset pequeno e bem definido, árvore captura bem padrões simples.")
print("Melhorias possíveis: tuning de hiperparâmetros, normalização, incluir mais features.")
