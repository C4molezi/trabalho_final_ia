# Resumo Automático dos Experimentos — AP5 Problema 1
- **Semente principal (`random_state`)**: 42
- **Divisão estratificada**: 1382 treino (80%) / 346 teste (20%)
- **Validação cruzada**: RepeatedStratifiedKFold (10×5 folds = 50 avaliações)

## Distribuição das Classes (Total / Treino / Teste)
- `unacc`: 1210 (70.02%) | Treino: 968 | Teste: 242
- `acc`: 384 (22.22%) | Treino: 307 | Teste: 77
- `good`: 69 (3.99%) | Treino: 55 | Teste: 14
- `vgood`: 65 (3.76%) | Treino: 52 | Teste: 13

## Melhor Configuração Selecionada na Validação Cruzada
- **Codificação vencedora**: `onehot`
- **`max_depth` selecionado**: `14`
- **F1-Macro CV (10×5-fold)**: 0.9425 ± 0.0351
- **F1-Macro Treino (CV)**: 1.0000 ± 0.0000
- **Sensibilidade a 10 sementes (5-fold CV)**: 0.9385 ± 0.0092
- **Profundidade efetiva da árvore ajustada**: 14
- **Número de folhas**: 74

## Melhores Resultados por Codificação (CV)
- **ordinal**: melhor `max_depth=12` -> Val F1-macro = 0.9398 ± 0.0251 | Treino F1-macro = 1.0000 | Val Acc = 0.9731
- **onehot**: melhor `max_depth=14` -> Val F1-macro = 0.9425 ± 0.0351 | Treino F1-macro = 1.0000 | Val Acc = 0.9740

## Avaliação Final no Conjunto de Teste (Uso Único)
- **Modelo escolhido**: Acurácia = 0.9913 | F1-macro = 0.9684
- **Baseline majoritário**: Acurácia = 0.6994 | F1-macro = 0.2058

| Classe | Precisão (Árvore) | Revocação (Árvore) | F1 (Árvore) | F1 (Baseline) | Suporte |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unacc` | 1.0000 | 1.0000 | 1.0000 | 0.8231 | 242 |
| `acc` | 0.9868 | 0.9740 | 0.9804 | 0.0000 | 77 |
| `good` | 0.8750 | 1.0000 | 0.9333 | 0.0000 | 14 |
| `vgood` | 1.0000 | 0.9231 | 0.9600 | 0.0000 | 13 |

## Importância Agregada dos Atributos (Redução de Entropia)
- `safety`: 0.2539 (25.39%)
- `persons`: 0.2411 (24.11%)
- `maint`: 0.1904 (19.04%)
- `buying`: 0.1411 (14.11%)
- `lug_boot`: 0.1098 (10.98%)
- `doors`: 0.0636 (6.36%)

## Top Regras SE-ENTÃO Extraídas (por suporte no treino)
1. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot ≠ med) **ENTÃO** `class = acc` *(suporte = 1, pureza = 100.0%, prof. = 9)*
2. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors ≠ 2) ∧ (doors ≠ 3) **ENTÃO** `class = acc` *(suporte = 1, pureza = 100.0%, prof. = 11)*
3. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors ≠ 2) ∧ (doors = 3) ∧ (persons ≠ 4) **ENTÃO** `class = acc` *(suporte = 1, pureza = 100.0%, prof. = 12)*
4. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors ≠ 2) ∧ (doors = 3) ∧ (persons = 4) ∧ (buying ≠ low) **ENTÃO** `class = unacc` *(suporte = 1, pureza = 100.0%, prof. = 13)*
5. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors ≠ 2) ∧ (doors = 3) ∧ (persons = 4) ∧ (buying = low) ∧ (maint ≠ vhigh) **ENTÃO** `class = acc` *(suporte = 1, pureza = 100.0%, prof. = 14)*
6. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors ≠ 2) ∧ (doors = 3) ∧ (persons = 4) ∧ (buying = low) ∧ (maint = vhigh) **ENTÃO** `class = unacc` *(suporte = 1, pureza = 100.0%, prof. = 14)*
7. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors = 2) ∧ (buying ≠ low) **ENTÃO** `class = unacc` *(suporte = 1, pureza = 100.0%, prof. = 11)*
8. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors = 2) ∧ (buying = low) ∧ (maint ≠ high) **ENTÃO** `class = unacc` *(suporte = 1, pureza = 100.0%, prof. = 12)*
9. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint ≠ med) ∧ (lug_boot = med) ∧ (doors = 2) ∧ (buying = low) ∧ (maint = high) **ENTÃO** `class = acc` *(suporte = 1, pureza = 100.0%, prof. = 12)*
10. **SE** (safety ≠ low) ∧ (persons ≠ 2) ∧ (buying ≠ vhigh) ∧ (buying ≠ high) ∧ (safety ≠ high) ∧ (lug_boot ≠ small) ∧ (maint ≠ low) ∧ (maint = med) ∧ (buying ≠ med) ∧ (doors ≠ 2) **ENTÃO** `class = good` *(suporte = 1, pureza = 100.0%, prof. = 10)*