"""
Comprehensive Performance Metrics Calculation Suite.
Includes Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrix.
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
    confusion_matrix,
)


def compute_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, Any]:
    """
    Computes a comprehensive dictionary of classification metrics.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # ROC and PR AUC
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    except Exception:
        roc_auc = 0.5
        fpr, tpr, roc_thresholds = np.array([0, 1]), np.array([0, 1]), np.array([0, 1])

    try:
        precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = float(auc(recalls, precisions))
    except Exception:
        pr_auc = 0.5
        precisions, recalls = np.array([1, 0]), np.array([0, 1])

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    
    fpr_rate = float(fp / (fp + tn + 1e-12))
    fnr_rate = float(fn / (fn + tp + 1e-12))

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": fpr_rate,
        "false_negative_rate": fnr_rate,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": precisions.tolist(), "recall": recalls.tolist()},
    }
