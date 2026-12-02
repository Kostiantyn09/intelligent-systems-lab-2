"""Головний скрипт конвеєра аналізу даних Heart Disease (UCI)."""

import json
from pathlib import Path

from src.data_loader import get_dataset_summary, load_dataset
from src.evaluator import (
    build_comparison_table,
    evaluate_model,
    plot_confusion_matrices,
    plot_hyperparameters_study,
    plot_kmeans_metrics,
    plot_model_comparison,
    plot_pca_clusters,
)
from src.models import (
    run_kmeans_analysis,
    save_model,
    study_lr_hyperparameters,
    study_rf_hyperparameters,
)
from src.preprocessor import preprocess_data, preprocess_full_for_clustering

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"
FIGURES_DIR = BASE_DIR / "figures"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"


def main() -> None:
    """Виконує повний цикл: завантаження, підготовку, навчання, оцінювання та кластеризацію."""
    print("=== 1. Завантаження та опис датасету ===")
    df = load_dataset(DATA_PATH)
    summary = get_dataset_summary(df)
    print(f"Кількість записів: {summary['n_rows']}, ознак: {summary['n_features']}")
    print(f"Пропуски до обробки: {summary['missing_total']} ({summary['missing_by_column']})")
    print(f"Розподіл класів (0 — здоровий, 1 — хвороба): {summary['class_distribution']}")

    print("\n=== 2. Попередня обробка даних ===")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(
        df, test_size=0.2, random_state=42
    )
    print(f"Розмір X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Кількість ознак після One-Hot кодування: {len(feature_names)}")

    print("\n=== 3. Дослідження гіперпараметрів ===")
    rf_study = study_rf_hyperparameters(
        X_train, y_train, X_test, y_test, n_estimators_list=(10, 50, 100), random_state=42
    )
    lr_study = study_lr_hyperparameters(
        X_train, y_train, X_test, y_test, c_values=(0.01, 0.1, 1.0), random_state=42
    )

    print("Random Forest (n_estimators):")
    for row in rf_study:
        print(
            f"  n_estimators={row['param_value']:3d} | "
            f"Acc={row['accuracy']:.4f} | Prec={row['precision']:.4f} | "
            f"Rec={row['recall']:.4f} | F1={row['f1']:.4f}"
        )

    print("Logistic Regression (C):")
    for row in lr_study:
        print(
            f"  C={row['param_value']:<4} | "
            f"Acc={row['accuracy']:.4f} | Prec={row['precision']:.4f} | "
            f"Rec={row['recall']:.4f} | F1={row['f1']:.4f}"
        )

    best_rf_entry = max(rf_study, key=lambda r: (r["f1"], r["accuracy"]))
    best_lr_entry = max(lr_study, key=lambda r: (r["f1"], r["accuracy"]))

    best_rf_metrics = evaluate_model(best_rf_entry["model"], X_test, y_test)
    best_lr_metrics = evaluate_model(best_lr_entry["model"], X_test, y_test)

    rf_label = f"Random Forest (n={best_rf_entry['param_value']})"
    lr_label = f"Logistic Regression (C={best_lr_entry['param_value']})"

    comparison_df = build_comparison_table(
        {
            rf_label: best_rf_metrics,
            lr_label: best_lr_metrics,
        }
    )
    print("\n=== 4. Порівняння найкращих моделей ===")
    print(comparison_df.to_string(index=False))

    # Вибір найкращої моделі за F1-score та збереження в models/model.pkl
    if best_lr_metrics["f1"] >= best_rf_metrics["f1"]:
        winner_name = lr_label
        winner_model = best_lr_entry["model"]
    else:
        winner_name = rf_label
        winner_model = best_rf_entry["model"]

    saved_path = save_model(
        {"model": winner_model, "scaler": scaler, "feature_names": feature_names, "model_name": winner_name},
        MODEL_PATH,
    )
    print(f"\nНайкраща модель ({winner_name}) збережена у {saved_path}")

    print("\n=== 5. Кластеризація K-means (k=2..10) та PCA ===")
    X_full_scaled, _ = preprocess_full_for_clustering(df)
    kmeans_res = run_kmeans_analysis(X_full_scaled, k_range=range(2, 11), random_state=42)
    for k, iner, sil in zip(
        kmeans_res["k_values"], kmeans_res["inertias"], kmeans_res["silhouette_scores"]
    ):
        print(f"  k={k:2d} | Inertia={iner:8.2f} | Silhouette={sil:.4f}")
    print(
        f"Оптимальне k = {kmeans_res['optimal_k']} "
        f"(Silhouette Score = {kmeans_res['best_silhouette']:.4f})"
    )
    evr = kmeans_res["explained_variance_ratio"]
    print(f"Пояснена дисперсія PCA: PC1={evr[0]*100:.2f}%, PC2={evr[1]*100:.2f}% (разом {(evr[0]+evr[1])*100:.2f}%)")

    # Побудова та збереження графіків
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_model_comparison(comparison_df, FIGURES_DIR / "model_comparison.png")
    plot_hyperparameters_study(rf_study, lr_study, FIGURES_DIR / "hyperparameters_study.png")
    plot_confusion_matrices(
        best_rf_metrics["confusion_matrix"],
        best_lr_metrics["confusion_matrix"],
        rf_label,
        lr_label,
        FIGURES_DIR / "confusion_matrices.png",
    )
    plot_kmeans_metrics(
        kmeans_res["k_values"],
        kmeans_res["inertias"],
        kmeans_res["silhouette_scores"],
        kmeans_res["optimal_k"],
        FIGURES_DIR / "kmeans_elbow_silhouette.png",
    )
    plot_pca_clusters(
        kmeans_res["pca_coords"],
        kmeans_res["labels"],
        evr,
        kmeans_res["optimal_k"],
        FIGURES_DIR / "kmeans_pca_clusters.png",
    )

    # Збереження точних метрик у JSON для звіту
    cluster_sizes = {
        str(int(c)): int((kmeans_res["labels"] == c).sum())
        for c in sorted(set(kmeans_res["labels"]))
    }
    metrics_payload = {
        "dataset_summary": summary,
        "preprocessing": {
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
            "encoded_features_count": len(feature_names),
            "feature_names": feature_names,
        },
        "rf_study": [
            {k: v for k, v in r.items() if k != "model"} for r in rf_study
        ],
        "lr_study": [
            {k: v for k, v in r.items() if k != "model"} for r in lr_study
        ],
        "best_models": {
            "random_forest": {"label": rf_label, "metrics": best_rf_metrics},
            "logistic_regression": {"label": lr_label, "metrics": best_lr_metrics},
            "winner": winner_name,
        },
        "kmeans": {
            "k_values": kmeans_res["k_values"],
            "inertias": [round(x, 2) for x in kmeans_res["inertias"]],
            "silhouette_scores": [round(x, 4) for x in kmeans_res["silhouette_scores"]],
            "optimal_k": kmeans_res["optimal_k"],
            "best_silhouette": round(kmeans_res["best_silhouette"], 4),
            "cluster_sizes": cluster_sizes,
            "pca_explained_variance": [round(x, 4) for x in evr],
        },
    }
    with open(FIGURES_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"\nГрафіки та зведені метрики збережено в каталозі {FIGURES_DIR}")


if __name__ == "__main__":
    main()
