# Atividade de Inteligência Artificial

Este repositório contém a atividade prática da disciplina de **Inteligência Artificial**, cujo objetivo foi aplicar algoritmos de classificação supervisionada em um dataset real, avaliando seus desempenhos.

🔗 Repositório: [atividade-ia](https://github.com/Guilhermezx7/atividade-ia)

---

## 📌 Estrutura do Projeto

- `atividade_ia.ipynb`: Notebook principal contendo todo o desenvolvimento da atividade, incluindo:
  - Escolha do dataset  
  - Pré-processamento dos dados  
  - Divisão em treino e teste  
  - Treinamento dos modelos  
  - Avaliação e comparação de resultados  
- `atividade_ia.pdf`: Exportação do notebook em formato PDF (para entrega).  
- `README.md`: Documento explicativo sobre o projeto.  

---

## 📂 Dataset Utilizado

Foi utilizado o **Iris Dataset**, disponível no `sklearn.datasets`.  

**Motivos da escolha:**  
- Dataset clássico para problemas de classificação.  
- Possui 150 amostras, com 4 features numéricas (comprimento e largura de pétalas e sépalas).  
- Bem equilibrado entre as 3 classes (setosa, versicolor e virginica).  
- Permite testar e comparar diferentes modelos de classificação de forma simples e clara.  

---

## 🎯 Objetivos

1. Compreender o conceito de **classificação supervisionada**.  
2. Aplicar os algoritmos:  
   - Decision Tree  
   - K-Nearest Neighbors (KNN)  
   - Logistic Regression  
3. Avaliar os modelos com métricas como:  
   - Acurácia  
   - Matriz de confusão  
   - Precisão, Recall e F1-Score  
4. Comparar os resultados de desempenho entre os modelos.  

---

## 🛠️ Tecnologias Utilizadas

- Python 3  
- Pandas  
- Numpy  
- Scikit-learn  
- Matplotlib  

---

## ▶️ Como Executar o Projeto

### 1. Clonar o repositório
```bash
git clone https://github.com/Guilhermezx7/atividade-ia.git
cd atividade-ia
```

### 2. Instalar as dependências
```bash
pip install pandas numpy scikit-learn matplotlib
```

### 3. Executar o notebook
Você pode rodar localmente ou no Google Colab:

- **Localmente** (com Jupyter Notebook ou VS Code):  
  ```bash
  jupyter notebook atividade_ia.ipynb
  ```

- **Google Colab**:  
  Basta abrir o arquivo `atividade_ia.ipynb` no Colab.

---

## 📊 Resultados

O gráfico a seguir mostra a comparação de acurácia entre os modelos:  

![Gráfico de Acurácia](imagens/comparacao_acuracia.png)

---


## Licença

Este projeto está licenciado sob a [MIT License](https://opensource.org/licenses/MIT).


## ✅ Conclusão

Os modelos apresentaram desempenhos semelhantes no dataset escolhido.  
Cada algoritmo possui vantagens e desvantagens dependendo do tipo de dado e problema, mas a **árvore de decisão** e a **regressão logística** mostraram resultados consistentes.  

---

## 👨‍💻 Autor

- Guilherme Augusto
