"""Unit-тести для модулів завантаження, підготовки даних і моделей ML."""

from pathlib import Path

import numpy as np
import pytest

from src.data_loader import load_dataset
from src.evaluator import evaluate_model
from src.models import (
    run_kmeans_analysis,
    train_logistic_regression,
    train_random_forest,
)
from src.preprocessor import preprocess_data, preprocess_full_for_clustering

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "dataset.csv"


@pytest.fixture(scope="module")
def raw_dataset():
    """Завантажує датасет Heart Disease один раз для модуля тестів."""
    return load_dataset(DATA_PATH)


@pytest.fixture(scope="module")
def prepared_splits(raw_dataset):
    """Готує навчальну та тестову вибірки."""
    return preprocess_data(raw_dataset, test_size=0.2, random_state=42)


def test_dataset_dimensions(raw_dataset):
    """Перевіряє коректність розмірності датасету та бінарність цільової змінної."""
    assert raw_dataset.shape == (303, 14)
    assert set(raw_dataset["target"].unique()) == {0, 1}


def test_preprocessing_no_nans_and_shapes(prepared_splits):
    """Перевіряє відсутність пропусків після імпутації та коректність розбиття 80/20."""
    X_train, X_test, y_train, y_test, _, feature_names = prepared_splits
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()
    assert X_train.shape[0] == len(y_train) == 242
    assert X_test.shape[0] == len(y_test) == 61
    assert X_train.shape[1] == X_test.shape[1] == len(feature_names)
    # Після StandardScaler середнє на train має бути близьким до 0
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-6)


def test_random_forest_trains_and_exceeds_baseline(prepared_splits):
    """Перевіряє навчання Random Forest та якість Accuracy > 0.5."""
    X_train, X_test, y_train, y_test, _, _ = prepared_splits
    model = train_random_forest(X_train, y_train, n_estimators=100, random_state=42)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape
    metrics = evaluate_model(model, X_test, y_test)
    assert metrics["accuracy"] > 0.5
    assert 0.0 <= metrics["f1"] <= 1.0


def test_logistic_regression_trains_and_exceeds_baseline(prepared_splits):
    """Перевіряє навчання Logistic Regression та якість Accuracy > 0.5."""
    X_train, X_test, y_train, y_test, _, _ = prepared_splits
    model = train_logistic_regression(X_train, y_train, C=0.1, random_state=42)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape
    metrics = evaluate_model(model, X_test, y_test)
    assert metrics["accuracy"] > 0.5
    assert 0.0 <= metrics["f1"] <= 1.0


def test_kmeans_clustering_and_silhouette(raw_dataset):
    """Перевіряє коректність кластеризації K-means та діапазон Silhouette Score."""
    X_full_scaled, _ = preprocess_full_for_clustering(raw_dataset)
    result = run_kmeans_analysis(X_full_scaled, k_range=range(2, 6), random_state=42)
    assert result["optimal_k"] in range(2, 6)
    assert -1.0 <= result["best_silhouette"] <= 1.0
    assert result["pca_coords"].shape == (303, 2)
