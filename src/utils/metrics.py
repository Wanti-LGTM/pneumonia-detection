from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

def compute_classification_metrics(y_true, y_pred, y_score, class_names):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="binary"),
        "recall": recall_score(y_true, y_pred, average="binary"),
        "f1": f1_score(y_true, y_pred, average="binary"),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, digits=4
        ),
        "roc_auc": roc_auc_score(y_true, y_score),
    }

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    metrics["roc_curve"] = {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }
    return metrics
