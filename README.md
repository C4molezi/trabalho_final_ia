# AP5 — Aprendizado de Máquina (Problema 1: Car Evaluation)

Implementação experimental e reprodutível de Árvores de Decisão (`DecisionTreeClassifier`, `criterion="entropy"`) aplicada à base **Car Evaluation** (UCI Machine Learning Repository, ID 19 — 1.728 registros, 6 atributos categóricos e 4 classes de aceitabilidade), desenvolvida para a Atividade Prática 5 da disciplina de Aprendizado de Máquina (UFSM – Campus Cachoeira do Sul).

## Requisitos e instalação
Recomenda-se Python 3.10 ou superior. Na raiz do projeto, crie um ambiente virtual e instale as dependências:
```text
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell/CMD)

pip install -r requirements.txt
```

## Como executar os experimentos
Para executar todo o fluxo experimental com saída imediata no terminal (-u desativa o buffer de impressão), execute na raiz do projeto:
```text
python3 -u run_experiments.py
```

## Estrutura do Projeto

```text
ap5_problema1_car_evaluation/
├── README.md                  # Instruções de instalação, arquitetura e execução
├── requirements.txt           # Dependências Python com versões mínimas
├── run_experiments.py         # Orquestrador principal (etapas a, b, c e d)
├── src/
│   ├── __init__.py            # Inicialização do pacote
│   ├── data_loader.py         # Download resiliente (ucimlrepo -> URL UCI -> cache) e validação
│   ├── modeling.py            # Pipelines scikit-learn, CV repetida, avaliação e regras SE-ENTÃO
│   └── visualization.py       # Geração dos 5 gráficos em 300 DPI (backend Agg)
├── data/
│   └── car.data               # Cache local gerado automaticamente na 1ª execução
└── outputs/
    ├── cv_results.csv         # Tabela completa da validação cruzada (profundidades 1..15 e None)
    ├── report_metrics.md      # Resumo automático com todas as métricas, importâncias e regras
    └── figures/               # Figuras PNG prontas para o relatório em PDF
        ├── fig1_distribuicao_classes.png
        ├── fig2_curvas_validacao_profundidade.png
        ├── fig3_matriz_confusao_teste.png
        ├── fig4_importancia_atributos.png
        └── fig5_arvore_primeiros_niveis.png
```

## Autor
Gabriel Augusto Camolezi
