import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

matplotlib.use('Agg')  # Configures headless execution for container servers
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_model_and_pipeline(models_dir: Path = Path("models")) -> tuple:
    """
    Loads serialized feature pipeline, label encoder, and native XGBoost model.
    """
    feature_pipeline = joblib.load(models_dir / "feature_pipeline.joblib")
    label_encoder = joblib.load(models_dir / "label_encoder.joblib")
    
    # Load native XGBoost model
    model = xgb.XGBClassifier()
    model.load_model(str(models_dir / "xgb_intent_model.json"))
    
    return feature_pipeline, label_encoder, model


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """
    Computes macro, weighted, and per-class precision, recall, and F1-score.
    """
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    
    report_dict = classification_report(
        y_true, 
        y_pred, 
        target_names=classes, 
        output_dict=True
    )
    
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report_dict
    }


def compute_roc_pr_auc(
    y_true: np.ndarray, 
    y_prob: np.ndarray, 
    classes: list[str]
) -> dict[str, Any]:
    """
    Computes One-vs-Rest ROC-AUC and PR-AUC for each intent class.
    """
    n_classes = len(classes)
    y_true_binarized = label_binarize(y_true, classes=range(n_classes))
    
    roc_auc_scores = {}
    pr_auc_scores = {}
    
    for i, class_name in enumerate(classes):
        # ROC AUC
        try:
            fpr, tpr, _ = roc_curve(y_true_binarized[:, i], y_prob[:, i])
            roc_auc_scores[class_name] = float(auc(fpr, tpr))
        except (ValueError, TypeError, IndexError):
            roc_auc_scores[class_name] = None
            
        # PR AUC
        try:
            precisions, recalls, _ = precision_recall_curve(y_true_binarized[:, i], y_prob[:, i])
            pr_auc_scores[class_name] = float(auc(recalls, precisions))
        except (ValueError, TypeError, IndexError):
            pr_auc_scores[class_name] = None
            
    # Compute macro averages
    macro_roc_auc = np.mean([v for v in roc_auc_scores.values() if v is not None])
    macro_pr_auc = np.mean([v for v in pr_auc_scores.values() if v is not None])
    
    return {
        "macro_roc_auc": float(macro_roc_auc),
        "macro_pr_auc": float(macro_pr_auc),
        "per_class_roc_auc": roc_auc_scores,
        "per_class_pr_auc": pr_auc_scores
    }


def plot_confusion_matrix_png(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    classes: list[str],
    save_path: Path
) -> None:
    """
    Generates a beautifully styled static heatmap representing the normalized confusion matrix.
    """
    cm_raw = confusion_matrix(y_true, y_pred)
    cm_normalized = confusion_matrix(y_true, y_pred, normalize="true")
    
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="white")
    
    # Generate labels with raw counts and percentages
    labels = np.asarray([
        f"{count}\n({pct:.1%})" 
        for count, pct in zip(cm_raw.flatten(), cm_normalized.flatten())
    ]).reshape(cm_raw.shape)
    
    sns.heatmap(
        cm_normalized, 
        annot=labels, 
        fmt="", 
        cmap="Blues", 
        xticklabels=classes, 
        yticklabels=classes,
        cbar=True,
        square=True,
        annot_kws={"size": 10}
    )
    
    plt.title("Normalized Confusion Matrix (Actual counts annotated)", fontsize=14, pad=20)
    plt.xlabel("Predicted Intent", fontsize=12, labelpad=10)
    plt.ylabel("Actual Intent", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved confusion matrix plot to: {save_path}")


def plot_multiclass_pr_curve_png(
    y_true: np.ndarray, 
    y_prob: np.ndarray, 
    classes: list[str],
    save_path: Path
) -> None:
    """
    Plots a multi-class Precision-Recall curve comparing all intents.
    """
    n_classes = len(classes)
    y_true_binarized = label_binarize(y_true, classes=range(n_classes))
    
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    for i, class_name in enumerate(classes):
        precisions, recalls, _ = precision_recall_curve(y_true_binarized[:, i], y_prob[:, i])
        pr_auc = auc(recalls, precisions)
        plt.plot(recalls, precisions, label=f"{class_name} (AUC = {pr_auc:.3f})")
        
    plt.title("Precision-Recall Curves (One-vs-Rest Comparison)", fontsize=14, pad=20)
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.legend(loc="lower left", fontsize=10, title="Classes & PR-AUC")
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved multi-class PR curve plot to: {save_path}")


def perform_threshold_tuning(
    y_true: np.ndarray, 
    y_prob: np.ndarray, 
    classes: list[str]
) -> dict[str, Any]:
    """
    Evaluates business KPIs (Deflection Rate, Escalation Rate, Deflection Accuracy)
    across a range of confidence thresholds to select the optimal Operating Point.
    """
    thresholds = np.arange(0.0, 1.0, 0.05)
    tuning_records = []
    
    best_threshold = 0.5
    max_deflection_rate = 0.0
    target_accuracy_bound = 0.95  # Target accuracy for deflected tickets
    
    for thresh in thresholds:
        max_probs = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
        
        # -1 represents a fallback escalation route
        final_preds = np.where(max_probs >= thresh, predictions, -1)
        
        total_samples = len(y_true)
        escalated_count = np.sum(final_preds == -1)
        deflected_count = np.sum(final_preds != -1)
        
        deflection_rate = deflected_count / total_samples
        escalation_rate = escalated_count / total_samples
        
        if deflected_count > 0:
            deflected_true = y_true[final_preds != -1]
            deflected_pred = final_preds[final_preds != -1]
            deflection_accuracy = accuracy_score(deflected_true, deflected_pred)
        else:
            deflection_accuracy = 1.0
            
        record = {
            "threshold": float(thresh),
            "deflection_rate": float(deflection_rate),
            "escalation_rate": float(escalation_rate),
            "deflection_accuracy": float(deflection_accuracy)
        }
        tuning_records.append(record)
        
        if deflection_accuracy >= target_accuracy_bound and deflection_rate > max_deflection_rate:
            max_deflection_rate = deflection_rate
            best_threshold = float(thresh)
            
    return {
        "best_operating_threshold": best_threshold,
        "target_deflection_accuracy_bound": target_accuracy_bound,
        "tuning_curves": tuning_records
    }


def run_evaluation_pipeline(
    test_df_path: Path = Path("data/processed/test_split.csv"),
    models_dir: Path = Path("models"),
    reports_dir: Path = Path("reports")
) -> dict[str, Any]:
    """
    Evaluates the model on the test split, outputs reports, and builds interactive metrics figures.
    """
    logger.info("Initializing Phase 8: Model Evaluation Pipeline...")
    
    if not test_df_path.exists():
        raise FileNotFoundError(f"Test split not found at {test_df_path}. Run training pipeline first!")
        
    test_df = pd.read_csv(test_df_path)
    
    pipeline, label_encoder, model = load_model_and_pipeline(models_dir)
    classes = list(label_encoder.classes_)
    
    X_test_transformed = pipeline.transform(test_df)
    y_test = label_encoder.transform(test_df["intent"])
    
    y_pred = model.predict(X_test_transformed)
    y_prob = model.predict_proba(X_test_transformed)
    
    metrics_summary = compute_metrics(y_test, y_pred, classes)
    auc_summary = compute_roc_pr_auc(y_test, y_prob, classes)
    tuning_summary = perform_threshold_tuning(y_test, y_prob, classes)
    
    # Save beautiful PNG plots for presentation slide decks
    plot_confusion_matrix_png(
        y_test, 
        y_pred, 
        classes, 
        reports_dir / "figures/confusion_matrix.png"
    )
    plot_multiclass_pr_curve_png(
        y_test, 
        y_prob, 
        classes, 
        reports_dir / "figures/precision_recall_curves.png"
    )
    
    evaluation_summary = {
        "metrics": metrics_summary,
        "auc_metrics": auc_summary,
        "threshold_tuning": tuning_summary
    }
    
    report_path = reports_dir / "model_evaluation_summary.json"
    with open(report_path, "w") as f:
        json.dump(evaluation_summary, f, indent=4)
        
    logger.info(f"Phase 8 complete! Evaluation report saved to: {report_path}")
    return evaluation_summary
