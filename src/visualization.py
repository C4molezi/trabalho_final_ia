"""Geração de gráficos de alta resolução para o relatório da AP5."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import plot_tree

from src.data_loader import CLASS_ORDER, FEATURE_COLS


def plot_class_distribution(y: pd.Series, save_path: Path) -> None:
    counts = y.value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    total = max(len(y), 1)
    pcts = counts / total * 100.0
    x_pos = np.arange(len(CLASS_ORDER), dtype=float)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]
    bars = ax.bar(
        x_pos,
        counts.to_numpy(dtype=float),
        color=colors,
        edgecolor="black",
        linewidth=0.6,
    )

    max_h = float(counts.max()) if len(counts) > 0 else 1.0
    for bar, count, pct in zip(bars, counts.to_numpy(), pcts.to_numpy()):
        h = float(bar.get_height())
        ax.text(
            float(bar.get_x() + bar.get_width() / 2.0),
            h + max_h * 0.02,
            f"{int(count)}\n({float(pct):.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("Distribuição das Classes na Base Car Evaluation (N = 1.728)", fontsize=11)
    ax.set_xlabel("Classe de Aceitabilidade")
    ax.set_ylabel("Número de Registros")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_ylim(0.0, max_h * 1.20)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_depth_curves(
    df_ord: pd.DataFrame, df_ohe: pd.DataFrame, save_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)

    for ax, df, title in [
        (axes[0], df_ord, "Codificação Ordinal"),
        (axes[1], df_ohe, "Codificação One-Hot"),
    ]:
        df_reset = df.reset_index(drop=True)
        n_rows = len(df_reset)
        x = np.arange(n_rows, dtype=float)
        labels = df_reset["depth_label"].astype(str).tolist()

        train_mean = df_reset["train_f1_mean"].to_numpy(dtype=float)
        train_std = df_reset["train_f1_std"].to_numpy(dtype=float)
        val_mean = df_reset["val_f1_mean"].to_numpy(dtype=float)
        val_std = df_reset["val_f1_std"].to_numpy(dtype=float)

        ax.plot(x, train_mean, "o-", label="Treino (F1-macro)", color="#1f77b4")
        ax.fill_between(
            x,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.15,
            color="#1f77b4",
        )

        ax.plot(x, val_mean, "s-", label="Validação CV (F1-macro)", color="#d62728")
        ax.fill_between(
            x,
            val_mean - val_std,
            val_mean + val_std,
            alpha=0.15,
            color="#d62728",
        )

        best_pos = int(np.argmax(val_mean))
        best_x = float(x[best_pos])
        best_val = float(val_mean[best_pos])
        best_lbl = labels[best_pos]

        ax.axvline(best_x, linestyle="--", color="green", alpha=0.7)
        ann_x = float(max(0.0, best_x - 4.0))
        ann_y = float(max(0.05, best_val - 0.14))
        ax.annotate(
            f"Melhor: depth={best_lbl}\n(F1={best_val:.4f})",
            xy=(best_x, best_val),
            xytext=(ann_x, ann_y),
            arrowprops=dict(arrowstyle="->", color="green"),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="green", alpha=0.85),
        )

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Profundidade Máxima (max_depth)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_ylabel("F1-Macro (Média ± DP em 10×5-fold CV)")
    fig.suptitle(
        "Curvas de Validação: Desempenho vs. Profundidade da Árvore (Entropia)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrix_fig(cm: np.ndarray, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_ORDER)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Classe Predita")
    ax.set_ylabel("Classe Verdadeira")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_feature_importances(
    aggregated: pd.Series, detailed: pd.Series, encoding: str, save_path: Path
) -> None:
    if encoding == "ordinal":
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        s = aggregated.sort_values(ascending=True)
        ax.barh(np.arange(len(s)), s.to_numpy(dtype=float), color="#4C72B0", edgecolor="black")
        ax.set_yticks(np.arange(len(s)))
        ax.set_yticklabels(s.index.astype(str))
        ax.set_title("Importância dos Atributos (Redução de Entropia — Ordinal)", fontsize=11)
        ax.set_xlabel("Importância Normalizada")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        s_agg = aggregated.sort_values(ascending=True)
        axes[0].barh(
            np.arange(len(s_agg)),
            s_agg.to_numpy(dtype=float),
            color="#4C72B0",
            edgecolor="black",
        )
        axes[0].set_yticks(np.arange(len(s_agg)))
        axes[0].set_yticklabels(s_agg.index.astype(str))
        axes[0].set_title("Importância Agregada por Atributo Original", fontsize=10.5)
        axes[0].set_xlabel("Soma das Importâncias das Dummies")
        axes[0].grid(axis="x", linestyle="--", alpha=0.4)

        s_det = detailed.head(10).sort_values(ascending=True)
        axes[1].barh(
            np.arange(len(s_det)),
            s_det.to_numpy(dtype=float),
            color="#55A868",
            edgecolor="black",
        )
        axes[1].set_yticks(np.arange(len(s_det)))
        axes[1].set_yticklabels(s_det.index.astype(str), fontsize=8)
        axes[1].set_title("Top 10 Variáveis Dummy (One-Hot)", fontsize=10.5)
        axes[1].set_xlabel("Importância Normalizada")
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_tree_top_levels(
    fitted_pipeline, encoding: str, save_path: Path, max_depth_plot: int = 3
) -> None:
    pre = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]

    if encoding == "ordinal":
        feat_names = list(FEATURE_COLS)
    else:
        feat_names = [
            str(n)
            for n in pre.named_transformers_["cat"].get_feature_names_out(FEATURE_COLS)
        ]

    fig, ax = plt.subplots(figsize=(16, 7.5))
    plot_tree(
        clf,
        max_depth=max_depth_plot,
        feature_names=feat_names,
        class_names=[str(c) for c in clf.classes_],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        f"Primeiros {max_depth_plot} Níveis da Árvore Selecionada ({encoding.upper()}, criterion='entropy')",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
