"""
ROOTX – SmartFarm AI
Model Evaluation & Report Generator

Reads the trained model metrics from models/model_metrics.json (or runs training if
not present), prints a full comparison report, and writes a Markdown evaluation
report and confusion matrix chart to models/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training.train_crop_model import MODELS_DIR, train_and_evaluate

METRICS_PATH = MODELS_DIR / "model_metrics.json"
REPORT_PATH = MODELS_DIR / "evaluation_report.md"
CM_IMAGE_PATH = MODELS_DIR / "best_model_confusion_matrix.png"


def load_or_train_metrics() -> dict[str, Any]:
    """Load persisted model metrics, or run training pipeline if missing."""
    if not METRICS_PATH.exists():
        return train_and_evaluate()
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_confusion_matrix_plot(metrics: dict[str, Any], out_path: Path = CM_IMAGE_PATH) -> Path:
    """Save a crisp heatmap of the best model's confusion matrix."""
    best_name = metrics["best_model_name"]
    cm = np.array(metrics["models"][best_name]["confusion_matrix"])
    classes = metrics["class_names"]

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=f"ROOTX Best Model Confusion Matrix ({best_name})",
        ylabel="True Crop Label",
        xlabel="Predicted Crop Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if cm[i, j] > thresh else "#1b4332",
                )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_markdown_report(metrics: dict[str, Any], out_path: Path = REPORT_PATH) -> Path:
    """Write a complete, non-fabricated evaluation report from actual measured metrics."""
    cleaning = metrics["cleaning_summary"]
    best_name = metrics["best_model_name"]

    lines = [
        "# ROOTX – Crop Recommendation Model Evaluation Report",
        "",
        "## 1. Dataset & Data Quality Summary",
        f"- **Dataset Path:** `{metrics['dataset_path']}`",
        f"- **Initial Rows:** {cleaning['initial_rows']}",
        f"- **Duplicate Rows Removed:** {cleaning['duplicate_rows_removed']}",
        f"- **Final Clean Rows:** {cleaning['final_rows']}",
        f"- **Target Classes (Crops):** {cleaning['num_crops']}",
        f"- **Split Strategy:** {metrics['split_strategy']} ({metrics['train_samples']} train / {metrics['test_samples']} test)",
        f"- **Cross-Validation Strategy:** {metrics['cv_strategy']}",
        "",
        "## 2. Classifier Comparison (Held-Out 20% Test Set & 5-Fold CV)",
        "",
        "| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | 5-Fold CV Accuracy | 5-Fold CV Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for name, m in metrics["models"].items():
        badge = " **(Selected)**" if name == best_name else ""
        lines.append(
            f"| {name}{badge} | {m['test_accuracy']:.4f} | {m['test_precision_macro']:.4f} | "
            f"{m['test_recall_macro']:.4f} | {m['test_f1_macro']:.4f} | "
            f"{m['cv_accuracy_mean']:.4f} ± {m['cv_accuracy_std']:.4f} | "
            f"{m['cv_f1_macro_mean']:.4f} ± {m['cv_f1_macro_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Selected Production Model: `{best_name}`",
            f"- Selected automatically by highest held-out Macro F1-score "
            f"(`{metrics['models'][best_name]['test_f1_macro']:.4f}`) and "
            f"5-fold CV Macro F1-score (`{metrics['models'][best_name]['cv_f1_macro_mean']:.4f}`).",
            "- Preprocessing (`StandardScaler` and `LabelEncoder`) was fitted strictly on the "
            "80% training split inside scikit-learn `Pipeline` objects to prevent data leakage.",
            "",
            "## 4. Random Forest Feature Importances (Global)",
            "",
            "| Feature | Importance |",
            "|---|---:|",
        ]
    )

    for feat, imp in sorted(
        metrics["rf_feature_importances"].items(), key=lambda item: item[1], reverse=True
    ):
        lines.append(f"| `{feat}` | {imp:.4f} |")

    lines.extend(
        [
            "",
            "> **Note on Feature Importance:** Feature importances measure predictive contribution "
            "within the trained Random Forest splits on this dataset and do not prove agronomic causation.",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    loaded_metrics = load_or_train_metrics()
    cm_file = save_confusion_matrix_plot(loaded_metrics)
    report_file = generate_markdown_report(loaded_metrics)
    print(f"Saved evaluation report to: {report_file}")
    print(f"Saved confusion matrix plot to: {cm_file}")
