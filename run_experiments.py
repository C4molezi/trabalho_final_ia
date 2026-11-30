"""Script principal da AP5 - Problema 1 (Car Evaluation)."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import CLASS_ORDER, load_car_evaluation
from src.modeling import (
    build_pipeline,
    evaluate_depths_cv,
    evaluate_majority_baseline,
    evaluate_on_test_once,
    extract_if_then_rules,
    get_feature_importances_aggregated,
)
from src.visualization import (
    plot_class_distribution,
    plot_confusion_matrix_fig,
    plot_depth_curves,
    plot_feature_importances,
    plot_tree_top_levels,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
DEPTHS = list(range(1, 16)) + [None]
CV_SPLITS = 5
CV_REPEATS = 10


def main() -> None:
    print("[1/5] Carregando base Car Evaluation e gerando gráfico de classes...", flush=True)
    out_dir = Path("outputs")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_car_evaluation()
    plot_class_distribution(y, fig_dir / "fig1_distribuicao_classes.png")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("[2/5] Executando validação cruzada no treino (Ordinal vs. One-Hot)...", flush=True)
    df_ord = evaluate_depths_cv(
        X_train, y_train, "ordinal", DEPTHS, CV_SPLITS, CV_REPEATS, RANDOM_STATE
    )
    df_ohe = evaluate_depths_cv(
        X_train, y_train, "onehot", DEPTHS, CV_SPLITS, CV_REPEATS, RANDOM_STATE
    )
    df_cv = pd.concat([df_ord, df_ohe], ignore_index=True)
    df_cv.to_csv(out_dir / "cv_results.csv", index=False)

    plot_depth_curves(df_ord, df_ohe, fig_dir / "fig2_curvas_validacao_profundidade.png")

    best_row = df_cv.sort_values(
        by=["val_f1_mean", "val_f1_std"], ascending=[False, True]
    ).iloc[0]
    best_encoding = str(best_row["encoding"])
    best_depth = (
        None if str(best_row["depth_label"]) == "None" else int(best_row["max_depth"])
    )

    seed_scores = []
    for seed in range(10):
        df_s = evaluate_depths_cv(
            X_train,
            y_train,
            best_encoding,
            [best_depth],
            n_splits=5,
            n_repeats=1,
            random_state=seed,
        )
        seed_scores.append(float(df_s.iloc[0]["val_f1_mean"]))

    print("[3/5] Avaliando modelo final (uso único no teste) e baseline majoritário...", flush=True)
    best_pipeline = build_pipeline(
        encoding=best_encoding,
        max_depth=best_depth,
        random_state=RANDOM_STATE,
    )
    test_res = evaluate_on_test_once(best_pipeline, X_train, y_train, X_test, y_test)
    base_res = evaluate_majority_baseline(X_train, y_train, X_test, y_test)

    plot_confusion_matrix_fig(
        test_res["confusion_matrix"],
        f"Matriz de Confusão no Teste ({best_encoding.upper()}, max_depth={best_depth})",
        fig_dir / "fig3_matriz_confusao_teste.png",
    )

    print("[4/5] Extraindo importâncias de atributos, árvore e regras SE-ENTÃO...", flush=True)
    detailed_imp, agg_imp = get_feature_importances_aggregated(
        best_pipeline, best_encoding
    )
    plot_feature_importances(
        agg_imp, detailed_imp, best_encoding, fig_dir / "fig4_importancia_atributos.png"
    )
    plot_tree_top_levels(
        best_pipeline,
        best_encoding,
        fig_dir / "fig5_arvore_primeiros_niveis.png",
        max_depth_plot=3,
    )
    rules = extract_if_then_rules(best_pipeline, best_encoding, top_k=10)

    print("[5/5] Salvando resumo em outputs/report_metrics.md...", flush=True)
    lines = [
        "# Resumo Automático dos Experimentos — AP5 Problema 1",
        f"- **Semente principal (`random_state`)**: {RANDOM_STATE}",
        f"- **Divisão estratificada**: {len(X_train)} treino ({100*(1-TEST_SIZE):.0f}%) / {len(X_test)} teste ({100*TEST_SIZE:.0f}%)",
        f"- **Validação cruzada**: RepeatedStratifiedKFold ({CV_REPEATS}×{CV_SPLITS} folds = {CV_SPLITS*CV_REPEATS} avaliações)",
        "",
        "## Distribuição das Classes (Total / Treino / Teste)",
    ]
    for cls in CLASS_ORDER:
        tot = int((y == cls).sum())
        tr = int((y_train == cls).sum())
        te = int((y_test == cls).sum())
        lines.append(
            f"- `{cls}`: {tot} ({tot/len(y)*100:.2f}%) | Treino: {tr} | Teste: {te}"
        )

    lines += [
        "",
        "## Melhor Configuração Selecionada na Validação Cruzada",
        f"- **Codificação vencedora**: `{best_encoding}`",
        f"- **`max_depth` selecionado**: `{best_depth}`",
        f"- **F1-Macro CV (10×5-fold)**: {best_row['val_f1_mean']:.4f} ± {best_row['val_f1_std']:.4f}",
        f"- **F1-Macro Treino (CV)**: {best_row['train_f1_mean']:.4f} ± {best_row['train_f1_std']:.4f}",
        f"- **Sensibilidade a 10 sementes (5-fold CV)**: {np.mean(seed_scores):.4f} ± {np.std(seed_scores, ddof=1):.4f}",
        f"- **Profundidade efetiva da árvore ajustada**: {best_pipeline.named_steps['classifier'].get_depth()}",
        f"- **Número de folhas**: {best_pipeline.named_steps['classifier'].get_n_leaves()}",
        "",
        "## Melhores Resultados por Codificação (CV)",
    ]
    for enc, df_sub in [("ordinal", df_ord), ("onehot", df_ohe)]:
        top = df_sub.loc[df_sub["val_f1_mean"].idxmax()]
        lines.append(
            f"- **{enc}**: melhor `max_depth={top['depth_label']}` -> "
            f"Val F1-macro = {top['val_f1_mean']:.4f} ± {top['val_f1_std']:.4f} | "
            f"Treino F1-macro = {top['train_f1_mean']:.4f} | Val Acc = {top['val_acc_mean']:.4f}"
        )

    lines += [
        "",
        "## Avaliação Final no Conjunto de Teste (Uso Único)",
        f"- **Modelo escolhido**: Acurácia = {test_res['accuracy']:.4f} | F1-macro = {test_res['f1_macro']:.4f}",
        f"- **Baseline majoritário**: Acurácia = {base_res['accuracy']:.4f} | F1-macro = {base_res['f1_macro']:.4f}",
        "",
        "| Classe | Precisão (Árvore) | Revocação (Árvore) | F1 (Árvore) | F1 (Baseline) | Suporte |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cls in CLASS_ORDER:
        m = test_res["report_dict"][cls]
        b = base_res["report_dict"][cls]
        lines.append(
            f"| `{cls}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {b['f1-score']:.4f} | {int(m['support'])} |"
        )

    lines += ["", "## Importância Agregada dos Atributos (Redução de Entropia)"]
    for feat, imp in agg_imp.items():
        lines.append(f"- `{feat}`: {imp:.4f} ({imp*100:.2f}%)")

    lines += ["", "## Top Regras SE-ENTÃO Extraídas (por suporte no treino)"]
    for i, r in enumerate(rules, 1):
        lines.append(
            f"{i}. **SE** {r['antecedent']} **ENTÃO** `class = {r['consequent']}` "
            f"*(suporte = {r['support']}, pureza = {r['purity']*100:.1f}%, prof. = {r['depth']})*"
        )

    summary_path = out_dir / "report_metrics.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Concluído! Resumo salvo em: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
