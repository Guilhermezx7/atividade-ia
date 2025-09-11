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
