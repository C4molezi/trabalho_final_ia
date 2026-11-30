"""Construção de pipelines, validação cruzada e extração de regras."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import CLASS_ORDER, FEATURE_COLS, ORDINAL_CATEGORIES


def build_pipeline(
    encoding: str,
    max_depth: Optional[int],
    random_state: int = 42,
) -> Pipeline:
    """Cria um Pipeline scikit-learn com codificação + árvore por entropia."""
    if encoding == "ordinal":
        encoder = OrdinalEncoder(categories=ORDINAL_CATEGORIES)
    elif encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        raise ValueError(f"Codificação desconhecida: {encoding}")

    preprocessor = ColumnTransformer(
        transformers=[("cat", encoder, FEATURE_COLS)],
        remainder="drop",
    )

    clf = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        random_state=random_state,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def evaluate_depths_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    encoding: str,
    depths: List[Optional[int]],
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Avalia max_depth via RepeatedStratifiedKFold exclusivamente no treino."""
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    rows = []
    for depth in depths:
        pipe = build_pipeline(
            encoding=encoding,
            max_depth=depth,
            random_state=random_state,
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1_macro", "accuracy"],
            return_train_score=True,
            n_jobs=1,
        )
        rows.append(
            {
                "encoding": encoding,
                "max_depth": depth if depth is not None else -1,
                "depth_label": str(depth) if depth is not None else "None",
                "train_f1_mean": float(np.mean(scores["train_f1_macro"])),
                "train_f1_std": float(np.std(scores["train_f1_macro"], ddof=1)),
                "val_f1_mean": float(np.mean(scores["test_f1_macro"])),
                "val_f1_std": float(np.std(scores["test_f1_macro"], ddof=1)),
                "train_acc_mean": float(np.mean(scores["train_accuracy"])),
                "val_acc_mean": float(np.mean(scores["test_accuracy"])),
                "gap_f1": float(
                    np.mean(scores["train_f1_macro"]) - np.mean(scores["test_f1_macro"])
                ),
            }
        )

    return pd.DataFrame(rows)


def evaluate_on_test_once(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict:
    """Ajusta no treino completo e avalia UMA ÚNICA VEZ no conjunto de teste."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )

    return {
        "y_pred": y_pred,
        "confusion_matrix": cm,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "report_dict": report_dict,
    }


def evaluate_majority_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict:
    """Avalia o baseline que sempre prevê a classe majoritária do treino."""
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_pred = dummy.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )

    return {
        "y_pred": y_pred,
        "confusion_matrix": cm,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "report_dict": report_dict,
    }


def _match_original_col(feat_name: str) -> str:
    """Associa um nome de feature (com ou sem prefixo) à coluna original."""
    clean_name = feat_name.split("__", 1)[-1]
    for col in sorted(FEATURE_COLS, key=len, reverse=True):
        if clean_name == col or clean_name.startswith(f"{col}_"):
            return col
    raise ValueError(f"Não foi possível mapear o atributo '{feat_name}' para FEATURE_COLS.")


def get_feature_importances_aggregated(
    fitted_pipeline: Pipeline, encoding: str
) -> Tuple[pd.Series, pd.Series]:
    """Retorna importâncias detalhadas (codificadas) e agregadas por atributo original."""
    pre = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]

    if encoding == "ordinal":
        names = list(FEATURE_COLS)
    else:
        ohe = pre.named_transformers_["cat"]
        names = [str(n) for n in ohe.get_feature_names_out(FEATURE_COLS)]

    detailed = pd.Series(
        np.asarray(clf.feature_importances_, dtype=float), index=names
    ).sort_values(ascending=False)

    if encoding == "ordinal":
        aggregated = detailed.copy()
    else:
        agg_dict = {col: 0.0 for col in FEATURE_COLS}
        for feat_name, imp in detailed.items():
            col = _match_original_col(str(feat_name))
            agg_dict[col] += float(imp)
        aggregated = pd.Series(agg_dict).sort_values(ascending=False)

    return detailed, aggregated


def _format_condition(
    feat_name: str, threshold: float, is_left: bool, encoding: str
) -> str:
    """Converte o corte numérico da árvore em proposição legível do domínio."""
    col = _match_original_col(feat_name)
    if encoding == "onehot":
        clean_name = feat_name.split("__", 1)[-1]
        val = clean_name[len(col) + 1 :] if clean_name.startswith(f"{col}_") else clean_name
        return f"({col} ≠ {val})" if is_left else f"({col} = {val})"

    col_idx = FEATURE_COLS.index(col)
    cats = ORDINAL_CATEGORIES[col_idx]
    cut = int(np.floor(threshold))
    cut = max(-1, min(cut, len(cats) - 2))
    selected = cats[: cut + 1] if is_left else cats[cut + 1 :]
    if len(selected) == 1:
        return f"({col} = {selected[0]})"
    return f"({col} ∈ {{{', '.join(selected)}}})"


def extract_if_then_rules(
    fitted_pipeline: Pipeline,
    encoding: str,
    top_k: int = 8,
) -> List[Dict]:
    """Extrai regras SE-ENTÃO (caminhos raiz->folha) ordenadas por suporte."""
    pre = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]
    tree = clf.tree_

    if encoding == "ordinal":
        feat_names = list(FEATURE_COLS)
    else:
        feat_names = [
            str(n)
            for n in pre.named_transformers_["cat"].get_feature_names_out(FEATURE_COLS)
        ]

    rules = []

    def recurse(node_id: int, conditions: List[str]):
        if tree.feature[node_id] == -2:
            counts = tree.value[node_id][0]
            total = int(np.sum(counts))
            pred_idx = int(np.argmax(counts))
            pred_class = str(clf.classes_[pred_idx])
            purity = float(counts[pred_idx] / total) if total > 0 else 0.0
            rules.append(
                {
                    "antecedent": " ∧ ".join(conditions) if conditions else "⊤",
                    "consequent": pred_class,
                    "support": total,
                    "purity": purity,
                    "depth": len(conditions),
                }
            )
            return

        fname = feat_names[int(tree.feature[node_id])]
        thresh = float(tree.threshold[node_id])
        left_cond = _format_condition(fname, thresh, True, encoding)
        right_cond = _format_condition(fname, thresh, False, encoding)
        recurse(int(tree.children_left[node_id]), conditions + [left_cond])
        recurse(int(tree.children_right[node_id]), conditions + [right_cond])

    recurse(0, [])
    rules.sort(key=lambda r: (r["support"], r["purity"]), reverse=True)
    return rules[:top_k]
