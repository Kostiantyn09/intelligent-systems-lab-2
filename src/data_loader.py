"""Модуль завантаження та первинного опису датасету Heart Disease (UCI)."""

from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd

EXPECTED_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def load_dataset(path: Union[str, Path]) -> pd.DataFrame:
    """Завантажує CSV-датасет Heart Disease і бінаризує цільову змінну.

    Символи '?' інтерпретуються як пропущені значення (NaN).
    Цільова змінна 'target' перетворюється на бінарну:
    0 — відсутність захворювання, 1 — наявність захворювання (вихідне значення > 0).

    Args:
        path: Шлях до CSV-файлу з датасетом.

    Returns:
        DataFrame із завантаженими ознаками та бінарною цільовою змінною.

    Raises:
        FileNotFoundError: Якщо файл за вказаним шляхом не існує.
        ValueError: Якщо в датасеті відсутні обов'язкові стовпці.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл датасету не знайдено: {file_path}")

    df = pd.read_csv(file_path, na_values=["?"])
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"У датасеті відсутні очікувані стовпці: {missing_cols}")

    for col in EXPECTED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["target"] = (df["target"] > 0).astype(int)
    return df


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Повертає базову статистику датасету для звітування та діагностики.

    Args:
        df: Завантажений DataFrame.

    Returns:
        Словник із кількістю записів, ознак, пропусків та розподілом класів.
    """
    missing_by_col = {
        col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0
    }
    class_counts = {
        str(k): int(v) for k, v in df["target"].value_counts().sort_index().items()
    }
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_features": int(df.shape[1] - 1),
        "missing_total": int(df.isna().sum().sum()),
        "missing_by_column": missing_by_col,
        "class_distribution": class_counts,
    }
