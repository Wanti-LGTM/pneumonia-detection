import json
from collections import Counter

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CLASS_NAMES,
    FIGURE_DIR,
    HISTORY_PATH,
    LAST_MODEL_PATH,
    LEARNING_RATE,
    LOG_DIR,
    MODEL_DIR,
    NUM_EPOCHS,
    NUM_WORKERS,
    RANDOM_SEED,
    TRAIN_CURVES_PATH,
    TRAIN_DIR,
    VAL_DIR,
    WEIGHT_DECAY,
)
from src.datasets.chest_xray_dataset import ChestXrayDataset
from src.models.resnet_classifier import build_resnet18
from src.utils.plotting import plot_training_curves
from src.utils.seed import set_seed
from src.utils.transforms import get_eval_transforms, get_train_transforms

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    avg_acc = correct / total
    return avg_loss, avg_acc

def main():
    set_seed(RANDOM_SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = ChestXrayDataset(TRAIN_DIR, transform=get_train_transforms())
    val_dataset = ChestXrayDataset(VAL_DIR, transform=get_eval_transforms())

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Class mapping: {train_dataset.class_to_idx}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = build_resnet18(num_classes=len(CLASS_NAMES)).to(device)

    # 从训练集实际统计各类别图片数，按 balanced 公式算权重。
    # 原先这里写死 [1.9441, 0.6730]，换数据集后会静默算错。
    counts = Counter(train_dataset.targets)
    class_weights = torch.tensor(
        [len(train_dataset) / (len(CLASS_NAMES) * counts[i]) for i in range(len(CLASS_NAMES))],
        dtype=torch.float32,
    ).to(device)
    print(f"Class weights: {class_weights.tolist()}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_acc = 0.0
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"Saved best model to: {BEST_MODEL_PATH}")

    torch.save(model.state_dict(), LAST_MODEL_PATH)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, TRAIN_CURVES_PATH)

    print(f"Saved last model to: {LAST_MODEL_PATH}")
    print(f"Saved training history to: {HISTORY_PATH}")
    print(f"Saved training curves to: {TRAIN_CURVES_PATH}")
    print(f"Training finished. Best val acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
