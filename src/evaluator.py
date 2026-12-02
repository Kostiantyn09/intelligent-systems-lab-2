"""Модуль оцінювання моделей та побудови графіків якості."""

from pathlib import Path
from typing import Any, Dict, List, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    """Обчислює метрики класифікації та матрицю плутанини для моделі.

    Args:
        model: Навчена модель класифікації з методом predict.
        X_test: Матриця тестових ознак.
        y_test: Справжні мітки класів.

    Returns:
        Словник із метриками Accuracy, Precision, Recall, F1-score та матрицею плутанини.
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def build_comparison_table(results_dict: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Формує зведену таблицю порівняння моделей класифікації.

    Args:
        results_dict: Словник вигляду {назва_моделі: словник_метрик}.

    Returns:
        DataFrame із метриками Accuracy, Precision, Recall та F1-score.
    """
    rows = []
    for model_name, metrics in results_dict.items():
        rows.append(
            {
                "Модель": model_name,
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-score": round(metrics["f1"], 4),
            }
        )
    return pd.DataFrame(rows)


def plot_model_comparison(
    comparison_df: pd.DataFrame, output_path: Union[str, Path]
) -> Path:
    """Будує стовпчикову діаграму порівняння метрик класифікаторів.

    Args:
        comparison_df: Зведена таблиця метрик моделей.
        output_path: Шлях для збереження PNG-файлу.

    Returns:
        Шлях збереженого зображення.
    """
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(metrics))
    width = 0.34
    colors = ["#2B6CB0", "#DD6B20"]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    for idx, (_, row) in enumerate(comparison_df.iterrows()):
        values = [row[m] for m in metrics]
        offset = (idx - 0.5) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=row["Модель"],
            color=colors[idx % len(colors)],
            edgecolor="#1A202C",
            linewidth=0.6,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("Значення метрики", fontsize=11)
    ax.set_title("Порівняння якості моделей класифікації (Heart Disease)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.5)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, loc="lower right", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_hyperparameters_study(
    rf_study: List[Dict[str, Any]],
    lr_study: List[Dict[str, Any]],
    output_path: Union[str, Path],
) -> Path:
    """Візуалізує вплив гіперпараметрів n_estimators (RF) та C (LR) на якість.

    Args:
        rf_study: Результати дослідження Random Forest.
        lr_study: Результати дослідження Logistic Regression.
        output_path: Шлях для збереження PNG-файлу.

    Returns:
        Шлях збереженого зображення.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)

    # Random Forest: n_estimators
    rf_x = [str(r["param_value"]) for r in rf_study]
    rf_acc = [r["accuracy"] for r in rf_study]
    rf_f1 = [r["f1"] for r in rf_study]
    axes[0].plot(rf_x, rf_acc, marker="o", linewidth=2, color="#2B6CB0", label="Accuracy")
    axes[0].plot(rf_x, rf_f1, marker="s", linewidth=2, linestyle="--", color="#38A169", label="F1-score")
    for xi, acc, f1 in zip(rf_x, rf_acc, rf_f1):
        axes[0].annotate(f"{acc:.3f}", (xi, acc), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        axes[0].annotate(f"{f1:.3f}", (xi, f1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5)
    axes[0].set_title("Random Forest: вплив n_estimators", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Кількість дерев (n_estimators)", fontsize=10)
    axes[0].set_ylabel("Значення метрики", fontsize=10)
    axes[0].set_ylim(0.70, 1.02)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=9)

    # Logistic Regression: C
    lr_x = [str(r["param_value"]) for r in lr_study]
    lr_acc = [r["accuracy"] for r in lr_study]
    lr_f1 = [r["f1"] for r in lr_study]
    axes[1].plot(lr_x, lr_acc, marker="o", linewidth=2, color="#DD6B20", label="Accuracy")
    axes[1].plot(lr_x, lr_f1, marker="s", linewidth=2, linestyle="--", color="#805AD5", label="F1-score")
    for xi, acc, f1 in zip(lr_x, lr_acc, lr_f1):
        axes[1].annotate(f"{acc:.3f}", (xi, acc), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        axes[1].annotate(f"{f1:.3f}", (xi, f1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5)
    axes[1].set_title("Logistic Regression: вплив параметра C", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Параметр регуляризації (C)", fontsize=10)
    axes[1].set_ylabel("Значення метрики", fontsize=10)
    axes[1].set_ylim(0.70, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right", fontsize=9)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_confusion_matrices(
    rf_cm: List[List[int]],
    lr_cm: List[List[int]],
    rf_label: str,
    lr_label: str,
    output_path: Union[str, Path],
) -> Path:
    """Будує дві матриці плутанини поруч для найкращих моделей RF та LR.

    Args:
        rf_cm: Матриця плутанини для Random Forest.
        lr_cm: Матриця плутанини для Logistic Regression.
        rf_label: Підпис заголовка для RF.
        lr_label: Підпис заголовка для LR.
        output_path: Шлях для збереження PNG-файлу.

    Returns:
        Шлях збереженого зображення.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=300)
    class_labels = ["Здоровий (0)", "Хвороба (1)"]

    for ax, cm, title, cmap in [
        (axes[0], np.array(rf_cm), rf_label, "Blues"),
        (axes[1], np.array(lr_cm), lr_label, "Oranges"),
    ]:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=class_labels,
            yticklabels=class_labels,
            annot_kws={"size": 13, "weight": "bold"},
            linewidths=0.8,
            linecolor="#CBD5E0",
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Прогнозований клас", fontsize=10)
        ax.set_ylabel("Фактичний клас", fontsize=10)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_kmeans_metrics(
    k_values: List[int],
    inertias: List[float],
    silhouette_scores: List[float],
    optimal_k: int,
    output_path: Union[str, Path],
) -> Path:
    """Будує графіки методу ліктя (Inertia) та Silhouette Score для K-means.

    Args:
        k_values: Перелік перевірених значень k.
        inertias: Значення інерції (WCSS) для кожного k.
        silhouette_scores: Значення Silhouette Score для кожного k.
        optimal_k: Оптимальна кількість кластерів.
        output_path: Шлях для збереження PNG-файлу.

    Returns:
        Шлях збереженого зображення.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)

    # Метод ліктя
    axes[0].plot(k_values, inertias, marker="o", linewidth=2, color="#2B6CB0")
    axes[0].axvline(optimal_k, color="#E53E3E", linestyle="--", alpha=0.8, label=f"Оптимальне k = {optimal_k}")
    axes[0].set_title("Метод ліктя (інерція WCSS)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Кількість кластерів (k)", fontsize=10)
    axes[0].set_ylabel("Інерція (Inertia)", fontsize=10)
    axes[0].set_xticks(k_values)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=9)

    # Silhouette Score
    axes[1].plot(k_values, silhouette_scores, marker="s", linewidth=2, color="#38A169")
    axes[1].axvline(optimal_k, color="#E53E3E", linestyle="--", alpha=0.8, label=f"Максимум при k = {optimal_k}")
    for k, score in zip(k_values, silhouette_scores):
        if k == optimal_k:
            axes[1].annotate(
                f"{score:.3f}",
                (k, score),
                textcoords="offset points",
                xytext=(8, 4),
                fontsize=9,
                fontweight="bold",
                color="#C53030",
            )
    axes[1].set_title("Оцінка якості кластеризації (Silhouette Score)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Кількість кластерів (k)", fontsize=10)
    axes[1].set_ylabel("Silhouette Score", fontsize=10)
    axes[1].set_xticks(k_values)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=9)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_pca_clusters(
    pca_coords: np.ndarray,
    labels: np.ndarray,
    explained_var: List[float],
    optimal_k: int,
    output_path: Union[str, Path],
) -> Path:
    """Візуалізує кластери K-means у 2D-просторі головних компонент (PCA).

    Args:
        pca_coords: Масив координат (n_samples, 2) після PCA.
        labels: Мітки кластерів K-means.
        explained_var: Частки поясненої дисперсії для PC1 та PC2.
        optimal_k: Кількість кластерів.
        output_path: Шлях для збереження PNG-файлу.

    Returns:
        Шлях збереженого зображення.
    """
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    cmap = plt.get_cmap("tab10")

    for cluster_id in range(optimal_k):
        mask = labels == cluster_id
        ax.scatter(
            pca_coords[mask, 0],
            pca_coords[mask, 1],
            s=46,
            alpha=0.84,
            color=cmap(cluster_id % 10),
            edgecolor="#FFFFFF",
            linewidth=0.5,
            label=f"Кластер {cluster_id} (n={int(mask.sum())})",
        )

    pc1_pct = explained_var[0] * 100
    pc2_pct = explained_var[1] * 100
    ax.set_title(
        f"Візуалізація кластерів K-means (k = {optimal_k}) у просторі PCA",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(f"Головна компонента 1 (PC1: {pc1_pct:.1f}% дисперсії)", fontsize=10.5)
    ax.set_ylabel(f"Головна компонента 2 (PC2: {pc2_pct:.1f}% дисперсії)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out
