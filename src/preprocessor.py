"""Модуль попередньої обробки даних: імпутація, кодування, масштабування."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_COLS = ["cp", "restecg", "slope", "thal"]
BINARY_COLS = ["sex", "fbs", "exang"]


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, List[str]]:
    """Виконує підготовку даних для навчання та тестування моделей класифікації.

    Щоб запобігти витоку даних (data leakage), спочатку виконується
    стратифіковане розбиття на навчальну і тестову вибірки, а вже потім
    параметри імпутації та масштабування обчислюються виключно на train.

    Етапи обробки:
        1. Стратифіковане розділення на train/test.
        2. Заповнення пропусків: медіаною для числових ознак, модою для категоріальних.
        3. One-Hot кодування категоріальних змінних (pd.get_dummies).
        4. Стандартизація ознак (StandardScaler).

    Args:
        df: Вхідний DataFrame із цільовим стовпцем 'target'.
        test_size: Частка тестової вибірки (за замовчуванням 0.2).
        random_state: Фіксований seed для відтворюваності.

    Returns:
        Кортеж (X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names).
    """
    X = df.drop(columns=["target"]).copy()
    y = df["target"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Імпутація пропусків за статистиками навчальної вибірки
    for col in NUMERIC_COLS:
        median_val = X_train[col].median()
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

    for col in CATEGORICAL_COLS + BINARY_COLS:
        mode_val = X_train[col].mode(dropna=True)[0]
        X_train[col] = X_train[col].fillna(mode_val)
        X_test[col] = X_test[col].fillna(mode_val)

    # Приведення категоріальних змінних до int перед One-Hot кодуванням
    for col in CATEGORICAL_COLS:
        X_train[col] = X_train[col].astype(int)
        X_test[col] = X_test[col].astype(int)

    X_train_enc = pd.get_dummies(
        X_train, columns=CATEGORICAL_COLS, drop_first=True, dtype=float
    )
    X_test_enc = pd.get_dummies(
        X_test, columns=CATEGORICAL_COLS, drop_first=True, dtype=float
    )
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0.0)

    feature_names = list(X_train_enc.columns)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def preprocess_full_for_clustering(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, List[str]]:
    """Готує повну матрицю ознак для неконтрольованої кластеризації (K-means).

    Args:
        df: Вхідний DataFrame із датасетом.

    Returns:
        Кортеж (X_scaled, feature_names) без цільової змінної.
    """
    X = df.drop(columns=["target"]).copy()

    for col in NUMERIC_COLS:
        X[col] = X[col].fillna(X[col].median())

    for col in CATEGORICAL_COLS + BINARY_COLS:
        X[col] = X[col].fillna(X[col].mode(dropna=True)[0])

    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype(int)

    X_enc = pd.get_dummies(X, columns=CATEGORICAL_COLS, drop_first=True, dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_enc)

    return X_scaled, list(X_enc.columns)
