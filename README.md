# Atividade de IA - Classificação Supervisionada

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Colab](https://img.shields.io/badge/Google_Colab-Notebook-orange)
![License](https://img.shields.io/badge/License-MIT-green)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](atividade_ia.ipynb)

## Descrição
Projeto de **classificação supervisionada** utilizando o dataset Iris.  
Foram comparados três algoritmos: **Decision Tree**, **KNN** e **Logistic Regression**, com métricas de avaliação (acurácia, f1-score e matriz de confusão) e gráfico comparativo de desempenho.

O notebook completo está disponível em [atividade_ia.pdf](atividade_ia.pdf).

---

## Estrutura do Projeto

- `01_imports.py` → Importações e explicações teóricas  
- `02_dataset.py` → Carregamento e exploração do dataset  
- `03_preprocessamento.py` → Pré-processamento e divisão treino/teste  
- `04_modelos.py` → Definição dos modelos  
- `05_treino_avaliacao.py` → Treinamento e avaliação dos modelos  
- `06_resultados.py` → Impressão dos resultados e gráfico comparativo  
- `07_conclusao.py` → Conclusões e melhorias sugeridas  
- `main.py` → Executa todas as etapas acima em sequência  

---

## Como Executar

### 1. Clonar o repositório
```bash
git clone https://github.com/Guilhermezx7/atividade-ia.git
cd atividade-ia
```

### 2. Criar ambiente virtual (opcional, recomendado)
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### 3. Instalar dependências
```bash
pip install -r requirements.txt
```

### 4. Rodar o projeto completo
```bash
python main.py
```

### 5. Executar arquivos individuais (exemplo)
```bash
python 02_dataset.py
```

---

## Licença
Este projeto está sob a licença [MIT](LICENSE).
