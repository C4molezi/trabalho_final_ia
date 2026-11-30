"""Carregamento reprodutível da base Car Evaluation (UCI id=19)."""

from pathlib import Path
from typing import Tuple
import urllib.request
import pandas as pd

COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
FEATURE_COLS = COLUMNS[:-1]
TARGET_COL = "class"

ORDINAL_CATEGORIES = [
    ["low", "med", "high", "vhigh"],
    ["low", "med", "high", "vhigh"],
    ["2", "3", "4", "5more"],
    ["2", "4", "more"],
    ["small", "med", "big"],
    ["low", "med", "high"],
]

CLASS_ORDER = ["unacc", "acc", "good", "vgood"]

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
)


def _normalize_car_df(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza nomes de colunas e remove espaços em branco extras."""
    df = df.copy()
    if df.shape[1] == len(COLUMNS):
        df.columns = COLUMNS
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def load_car_evaluation(
    cache_path: Path = Path("data/car.data"),
) -> Tuple[pd.DataFrame, pd.Series]:
    """Carrega a base Car Evaluation priorizando ucimlrepo -> URL UCI -> cache local."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df = None

    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=19)
        data_obj = getattr(dataset, "data", None)
        features = getattr(data_obj, "features", None)
        targets = getattr(data_obj, "targets", None)
        if features is not None and targets is not None:
            df = pd.concat(
                [pd.DataFrame(features), pd.DataFrame(targets)], axis=1
            )
            df = _normalize_car_df(df)
            df.to_csv(cache_path, index=False, header=False)
    except Exception:
        df = None

    if df is None:
        try:
            urllib.request.urlretrieve(UCI_URL, cache_path)
            raw = pd.read_csv(cache_path, header=None)
            df = _normalize_car_df(raw)
        except Exception:
            if cache_path.exists():
                raw = pd.read_csv(cache_path, header=None)
                df = _normalize_car_df(raw)
            else:
                raise RuntimeError(
                    "Não foi possível obter 'car.data' via ucimlrepo, URL UCI ou cache local."
                )

    assert len(df) == 1728, f"Esperado 1728 registros, obtido {len(df)}."
    assert df.isna().sum().sum() == 0, "Foram encontrados valores ausentes."

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y
