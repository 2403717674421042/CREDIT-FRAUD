"""Model evaluation metrics and publication-quality visualization helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FEATURE_LABELS, IMAGES_DIR

# Consistent dark-navy financial analytics theme for Matplotlib figures
BG_DARK = "#0B1220"
CARD_DARK = "#111B2E"
TEXT_LIGHT = "#E6EDF7"
TEXT_MUTED = "#94A3B8"
GRID_COLOR = "#1E2D4A"
BLUE_PRIMARY = "#3B82F6"
CYAN_ACCENT = "#06B6D4"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#EF4444"


def _apply_dark_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": CARD_DARK,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_LIGHT,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_LIGHT,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.6,
            "legend.facecolor": CARD_DARK,
            "legend.edgecolor": GRID_COLOR,
            "font.family": "DejaVu Sans",
        }
    )


def format_feature_label(encoded_name: str) -> str:
    """Convert OneHot-encoded column names into readable labels."""
    if encoded_name in FEATURE_LABELS:
        return FEATURE_LABELS[encoded_name]
    for base, label in FEATURE_LABELS.items():
        prefix = f"{base}_"
        if encoded_name.startswith(prefix):
            val = (
                encoded_name[len(prefix) :]
                .replace("DEBTCONSOLIDATION", "Debt Consolidation")
                .replace("HOMEIMPROVEMENT", "Home Improvement")
                .replace("_", " ")
                .title()
            )
            return f"{label}: {val}"
    return encoded_name.replace("_", " ").title()


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict:
    """Compute comprehensive classification metrics for imbalanced credit data."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=["No Default (0)", "Default (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=["No Default (0)", "Default (1)"],
        zero_division=0,
    )

    # Downsample ROC / PR curves cleanly for lightweight JSON storage
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    roc_idx = np.linspace(0, len(fpr) - 1, min(120, len(fpr)), dtype=int)
    pr_idx = np.linspace(0, len(rec) - 1, min(120, len(rec)), dtype=int)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "curves": {
            "roc": {
                "fpr": [round(float(x), 4) for x in fpr[roc_idx]],
                "tpr": [round(float(x), 4) for x in tpr[roc_idx]],
            },
            "pr": {
                "recall": [round(float(x), 4) for x in rec[pr_idx]],
                "precision": [round(float(x), 4) for x in prec[pr_idx]],
            },
        },
    }


def generate_evaluation_plots(
    eval_results: Dict[str, Dict],
    y_test: np.ndarray,
    probas_map: Dict[str, np.ndarray],
    feature_importances: List[Dict],
    output_dir: Path = IMAGES_DIR,
) -> Dict[str, str]:
    """Generate and save all 5 evaluation charts to disk."""
    _apply_dark_theme()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, str] = {}

    model_labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
    }
    colors = {
        "logistic_regression": CYAN_ACCENT,
        "random_forest": BLUE_PRIMARY,
    }

    # 1. Side-by-side Confusion Matrix Heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (key, res) in zip(axes, eval_results.items()):
        cm = np.array(res["confusion_matrix"]["matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Predicted:\nNo Default (0)", "Predicted:\nDefault (1)"],
            yticklabels=["Actual:\nNo Default (0)", "Actual:\nDefault (1)"],
            annot_kws={"size": 13, "weight": "bold"},
            linewidths=1.5,
            linecolor=BG_DARK,
        )
        ax.set_title(
            f"{model_labels.get(key, key)}\n(Recall={res['recall']:.3f}, ROC-AUC={res['roc_auc']:.3f})",
            fontsize=12,
            fontweight="bold",
            pad=12,
            color=TEXT_LIGHT,
        )
        ax.tick_params(colors=TEXT_LIGHT)
    fig.suptitle(
        "Confusion Matrix Heatmaps — Actual vs. Predicted Loan Status",
        fontsize=14,
        fontweight="bold",
        color=TEXT_LIGHT,
        y=1.02,
    )
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrices.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    saved_paths["confusion_matrices"] = str(cm_path)

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(8.2, 6))
    for key, proba in probas_map.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val = eval_results[key]["roc_auc"]
        ax.plot(
            fpr,
            tpr,
            lw=2.5,
            color=colors.get(key, BLUE_PRIMARY),
            label=f"{model_labels.get(key, key)} (AUC = {auc_val:.4f})",
        )
    ax.plot([0, 1], [0, 1], "--", lw=1.5, color=TEXT_MUTED, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    ax.set_title("ROC Curve Comparison — Held-Out Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    plt.tight_layout()
    roc_path = output_dir / "roc_curve.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    saved_paths["roc_curve"] = str(roc_path)

    # 3. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(8.2, 6))
    baseline = float(np.mean(y_test))
    for key, proba in probas_map.items():
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap_val = eval_results[key]["pr_auc"]
        ax.plot(
            rec,
            prec,
            lw=2.5,
            color=colors.get(key, BLUE_PRIMARY),
            label=f"{model_labels.get(key, key)} (PR-AUC = {ap_val:.4f})",
        )
    ax.axhline(
        baseline,
        linestyle="--",
        lw=1.5,
        color=AMBER,
        label=f"No-Skill Baseline (Prevalence = {baseline:.3f})",
    )
    ax.set_xlabel("Recall (Default Class)", fontsize=11)
    ax.set_ylabel("Precision (Default Class)", fontsize=11)
    ax.set_title("Precision-Recall Curve — Minority Class Focus", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    plt.tight_layout()
    pr_path = output_dir / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    saved_paths["precision_recall_curve"] = str(pr_path)

    # 4. Model Comparison Grouped Bar Chart
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_names = ["Accuracy", "Precision", "Recall\n(Default)", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.8))
    keys = list(eval_results.keys())
    for i, key in enumerate(keys):
        vals = [eval_results[key][m] for m in metrics]
        offset = (i - (len(keys) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=model_labels.get(key, key),
            color=colors.get(key, BLUE_PRIMARY),
            edgecolor=BG_DARK,
            linewidth=0.8,
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT_LIGHT,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=11)
    ax.set_title("Model Performance Comparison — Held-Out Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    plt.tight_layout()
    comp_path = output_dir / "model_comparison.png"
    fig.savefig(comp_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    saved_paths["model_comparison"] = str(comp_path)

    # 5. Feature Importance Chart (Random Forest Top 15)
    top_fi = feature_importances[:15]
    if top_fi:
        labels = [item["label"] for item in reversed(top_fi)]
        scores = [item["importance"] for item in reversed(top_fi)]
        fig, ax = plt.subplots(figsize=(10, 6.8))
        bar_colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(scores)))
        bars = ax.barh(labels, scores, color=bar_colors, edgecolor=BG_DARK, height=0.72)
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.002,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}",
                va="center",
                ha="left",
                fontsize=8.5,
                color=TEXT_LIGHT,
            )
        ax.set_xlabel("Mean Decrease in Impurity (Relative Importance)", fontsize=11)
        ax.set_title(
            "Top 15 Feature Importances — Random Forest (Predictive Influence, Non-Causal)",
            fontsize=12.5,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlim(0, max(scores) * 1.18)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        fi_path = output_dir / "feature_importance.png"
        fig.savefig(fi_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
        plt.close(fig)
        saved_paths["feature_importance"] = str(fi_path)

    return saved_paths
