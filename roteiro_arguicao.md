O roteiro abaixo está cronometrado para **~4 min 45 s a 5 min 00 s** (ritmo natural de ~130 palavras/minuto), cobrindo todas as decisões do código e perguntas esperadas pelo professor:

### **[0:00 – 0:45] Contextualização e Rigor Metodológico (Pipeline)**
> "Olá, professor. Neste trabalho eu resolvi o **Problema 1**, aplicando árvores de decisão com critério de entropia (`DecisionTreeClassifier(criterion='entropy')`) à base **Car Evaluation**, que possui 1.728 registros, 6 atributos categóricos e 4 classes de aceitabilidade.
>
> Desde o início, estruturei o projeto de forma modular para impedir qualquer vazamento de informação: primeiro eu fixei a semente aleatória em `random_state = 42` e fiz uma divisão **estratificada de 80% para treino e 20% para teste**. O conjunto de teste ficou completamente isolado e só foi usado uma única vez na avaliação final. Todo o pré-processamento e o classificador foram encapsulados em um `Pipeline` do `scikit-learn`, garantindo que cada codificação fosse ajustada exclusivamente dentro das dobras de treino durante a validação cruzada."

### **[0:45 – 1:45] Etapa (a): Desbalanceamento, Split 80/20 e Codificações**
> "Na análise exploratória, o ponto central é o desbalanceamento severo: 70% da base é `unacc`, 22% é `acc`, e as classes `good` e `vgood` juntas somam menos de 8%. Por isso a estratificação foi indispensável e o split **80/20** foi o melhor equilíbrio: deixou cerca de 52 a 55 exemplos das classes raras no treino — o suficiente para ter cerca de 10 exemplos por dobra na validação 5-fold — e manteve 13 a 14 exemplos de cada classe rara no teste para uma avaliação confiável.
>
> Como os 6 atributos têm ordem semântica natural, comparei duas codificações: a **Ordinal**, que preserva a escala crescente em 6 colunas, e a **One-Hot**, que expande para 21 colunas binárias sem assumir ordem."

### **[1:45 – 2:55] Etapa (b): Escolha de `max_depth`, Overfitting e Ordinal vs. One-Hot**
> "Para escolher a profundidade máxima `max_depth` sem depender de uma única partição, usei **validação cruzada estratificada repetida** — 10 repetições de 5 dobras, totalizando 50 avaliações por configuração — otimizando o **F1-macro**, para dar peso igual às quatro classes.
>
> Nas curvas de validação, vemos claro *underfitting* até profundidade 4, porque a árvore só consegue separar os grandes blocos de `unacc`. A partir da profundidade `[falar o valor do seu report_metrics.md]`, o treino chega perto de 1,00 e a validação estabiliza ou cai levemente, marcando o início do *overfitting* estrutural. Comparando as duas codificações, a **Ordinal** se mostrou mais eficiente e compacta: como a base é monotônica, um único corte ordinal como `buying <= 1.5` já separa `{low, med}` de `{high, vhigh}`, enquanto o One-Hot precisa encadear vários testes binários para fazer o mesmo."

### **[2:55 – 3:55] Etapa (c): Avaliação Final no Teste e Crítica à Acurácia**
> "Travado o melhor pipeline, avaliei o modelo uma única vez no teste e comparei com o baseline que sempre prevê a classe majoritária `unacc`. Esse baseline atinge **69,94% de acurácia**, mas tem **F1-macro de apenas 0,2058**, porque acerta zero instâncias das outras três classes. Isso mostra por que a acurácia sozinha é enganosa aqui: um modelo poderia errar 100% dos carros `good` e `vgood` e ainda ter mais de 92% de acurácia.
>
> Já o nosso modelo atingiu `[falar Acurácia e F1-macro do teste]`. Na matriz de confusão, os maiores desafios aparecem exatamente nas classes **`good` e `vgood`**, tanto pelo baixo suporte estatístico no treino quanto pelo fato de exigirem uma conjunção simultânea de condições favoráveis em quase todos os atributos, além de ficarem em uma faixa ordinal estreita entre `acc` e `vgood`."

### **[3:55 – 5:00] Etapa (d): Interpretabilidade e Lógica Proposicional**
> "Por fim, na interpretação, a redução de entropia mostra que **`safety`** e **`persons`** dominam a árvore nos primeiros níveis, funcionando como filtros eliminatórios: se `safety = low` ou `persons = 2`, o carro é imediatamente classificado como `unacc` com 100% de pureza. Atributos como `lug_boot` e `doors` só entram nos níveis mais profundos para refinar casos de fronteira.
>
> Formalmente, cada caminho da raiz até uma folha equivale a uma cláusula conjuntiva **SE–ENTÃO**, e a união das folhas de uma mesma classe forma uma expressão em **Forma Normal Disjuntiva (FND)** da lógica proposicional. Diferente do sistema especialista DEX original — que reutilizava conceitos intermediários como `PRICE` e `COMFORT` — a árvore achata as regras nos atributos originais, gerando replicação de subárvores, mas mantendo regras totalmente coerentes com o senso comum automotivo. Obrigado!"
