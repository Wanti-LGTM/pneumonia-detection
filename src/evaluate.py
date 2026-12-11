import json
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    LOG_DIR,
    NUM_WORKERS,
    ROC_CURVE_PATH,
    TEST_DIR,
)
from src.datasets.chest_xray_dataset import ChestXrayDataset
from src.models.resnet_classifier import build_resnet18
from src.utils.logger import get_logger
from src.utils.metrics import compute_classification_metrics
from src.utils.plotting import plot_confusion_matrix, plot_roc_curve
from src.utils.transforms import get_eval_transforms

def main():
    log_file = LOG_DIR / f"evaluate_{datetime.now():%Y%m%d_%H%M%S}.log"
    logger = get_logger("evaluate", log_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    test_dataset = ChestXrayDataset(TEST_DIR, transform=get_eval_transforms())
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    logger.info(f"Test samples: {len(test_dataset)}")

    model = build_resnet18(num_classes=len(CLASS_NAMES)).to(device)
    state_dict = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    logger.info(f"Loaded model from: {BEST_MODEL_PATH}")

    y_true = []
    y_pred = []
    y_score = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().tolist()
            preds = outputs.argmax(dim=1).cpu().tolist()

            y_score.extend(probs)
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    metrics = compute_classification_metrics(y_true, y_pred, y_score, CLASS_NAMES)

    logger.info(f"Test Accuracy : {metrics['accuracy']:.4f}")
    logger.info(f"Test Precision: {metrics['precision']:.4f}")
    logger.info(f"Test Recall   : {metrics['recall']:.4f}")
    logger.info(f"Test F1-score : {metrics['f1']:.4f}")
    logger.info(f"Test ROC AUC  : {metrics['roc_auc']:.4f}")
    logger.info("Confusion Matrix:")
    logger.info(str(metrics["confusion_matrix"]))
    logger.info("Classification Report:")
    for line in metrics["classification_report"].splitlines():
        logger.info(line)

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        CLASS_NAMES,
        CONFUSION_MATRIX_PATH,
    )
    plot_roc_curve(
        metrics["roc_curve"]["fpr"],
        metrics["roc_curve"]["tpr"],
        metrics["roc_auc"],
        ROC_CURVE_PATH,
    )

    summary = {
        "accuracy": round(float(metrics["accuracy"]), 4),
        "precision": round(float(metrics["precision"]), 4),
        "recall": round(float(metrics["recall"]), 4),
        "f1": round(float(metrics["f1"]), 4),
        "roc_auc": round(float(metrics["roc_auc"]), 4),
        "class_names": CLASS_NAMES,
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
        "best_model_path": str(BEST_MODEL_PATH),
        "confusion_matrix_path": str(CONFUSION_MATRIX_PATH),
        "roc_curve_path": str(ROC_CURVE_PATH),
    }

    metrics_summary_path = LOG_DIR / "metrics_summary.json"
    with open(metrics_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")
    logger.info(f"Saved ROC curve to: {ROC_CURVE_PATH}")
    logger.info(f"Saved metrics summary to: {metrics_summary_path}")

if __name__ == "__main__":
    main()
