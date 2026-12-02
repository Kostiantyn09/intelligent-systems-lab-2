"""Модуль навчання моделей класифікації, кластеризації та збереження артефактів."""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Union

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, silhouette_score


def train_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Навчає класифікатор Random Forest на переданій вибірці.

    Args:
        X: Матриця ознак навчальної вибірки.
        y: Вектор цільових міток.
        n_estimators: Кількість дерев у лісі (за замовчуванням 100).
        random_state: Фіксований seed для відтворюваності.

    Returns:
        Навчена модель RandomForestClassifier.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    random_state: int = 42,
) -> LogisticRegression:
    """Навчає модель логістичної регресії з L2-регуляризацією.

    Args:
        X: Матриця ознак навчальної вибірки.
        y: Вектор цільових міток.
        C: Обернений параметр сили регуляризації (за замовчуванням 1.0).
        random_state: Фіксований seed для відтворюваності.

    Returns:
        Навчена модель LogisticRegression.
    """
    model = LogisticRegression(
        C=C,
        max_iter=1000,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


def study_rf_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_estimators_list: Iterable[int] = (10, 50, 100),
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Досліджує вплив кількості дерев n_estimators на якість Random Forest.

    Args:
        X_train: Навчальні ознаки.
        y_train: Навчальні мітки.
        X_test: Тестові ознаки.
        y_test: Тестові мітки.
        n_estimators_list: Послідовність значень n_estimators для перевірки.
        random_state: Фіксований seed.

    Returns:
        Список словників із метриками для кожного значення n_estimators.
    """
    results = []
    for n_est in n_estimators_list:
        model = train_random_forest(
            X_train, y_train, n_estimators=n_est, random_state=random_state
        )
        preds = model.predict(X_test)
        results.append(
            {
                "param_name": "n_estimators",
                "param_value": int(n_est),
                "accuracy": float(accuracy_score(y_test, preds)),
                "precision": float(precision_score(y_test, preds, zero_division=0)),
                "recall": float(recall_score(y_test, preds, zero_division=0)),
                "f1": float(f1_score(y_test, preds, zero_division=0)),
                "model": model,
            }
        )
    return results


def study_lr_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    c_values: Iterable[float] = (0.01, 0.1, 1.0),
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Досліджує вплив параметра регуляризації C на якість Logistic Regression.

    Args:
        X_train: Навчальні ознаки.
        y_train: Навчальні мітки.
        X_test: Тестові ознаки.
        y_test: Тестові мітки.
        c_values: Послідовність значень параметра C.
        random_state: Фіксований seed.

    Returns:
        Список словників із метриками для кожного значення C.
    """
    results = []
    for c_val in c_values:
        model = train_logistic_regression(
            X_train, y_train, C=c_val, random_state=random_state
        )
        preds = model.predict(X_test)
        results.append(
            {
                "param_name": "C",
                "param_value": float(c_val),
                "accuracy": float(accuracy_score(y_test, preds)),
                "precision": float(precision_score(y_test, preds, zero_division=0)),
                "recall": float(recall_score(y_test, preds, zero_division=0)),
                "f1": float(f1_score(y_test, preds, zero_division=0)),
                "model": model,
            }
        )
    return results


def run_kmeans_analysis(
    X_scaled: np.ndarray,
    k_range: Iterable[int] = range(2, 11),
    random_state: int = 42,
) -> Dict[str, Any]:
    """Виконує кластеризацію K-means для діапазону k та проєкцію PCA (2D).

    Args:
        X_scaled: Масштабована матриця ознак.
        k_range: Діапазон кількості кластерів k (за замовчуванням 2..10).
        random_state: Фіксований seed для відтворюваності.

    Returns:
        Словник із значеннями k, інерціями, Silhouette Score, оптимальним k,
        мітками кластерів та 2D-координатами PCA.
    """
    k_values = list(k_range)
    inertias: List[float] = []
    silhouette_scores: List[float] = []
    models: Dict[int, KMeans] = {}

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouette_scores.append(float(silhouette_score(X_scaled, labels)))
        models[k] = km

    best_idx = int(np.argmax(silhouette_scores))
    optimal_k = k_values[best_idx]
    optimal_labels = models[optimal_k].labels_

    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_scaled)

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouette_scores": silhouette_scores,
        "optimal_k": optimal_k,
        "best_silhouette": silhouette_scores[best_idx],
        "labels": optimal_labels,
        "pca_coords": pca_coords,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }


def save_model(model: Any, path: Union[str, Path]) -> Path:
    """Серіалізує навчену модель на диск за допомогою joblib.

    Args:
        model: Навчена модель або пайплайн.
        path: Цільовий шлях файлу (наприклад, models/model.pkl).

    Returns:
        Об'єкт Path збереженого файлу.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def load_model(path: Union[str, Path]) -> Any:
    """Завантажує раніше збережену модель із диска.

    Args:
        path: Шлях до файлу моделі.

    Returns:
        Десеріалізований об'єкт моделі.
    """
    return joblib.load(Path(path))
