"""用 Grad-CAM 可视化模型在 test 图上看重哪里：每个类别各取 2 张预测正确的样本。"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不弹窗，直接保存成文件
import matplotlib.pyplot as plt
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BEST_MODEL_PATH, CLASS_NAMES, FIGURE_DIR, IMAGE_SIZE, TEST_DIR
from src.models.resnet_classifier import build_resnet18
from src.utils.gradcam import GradCAM
from src.utils.transforms import get_eval_transforms


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model.eval()

    cam = GradCAM(model)
    transform = get_eval_transforms()

    # 每个类别挑 2 张预测正确的样本，避免拿错例做"解释"
    picks: dict[int, list[Path]] = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        picks[cls_idx] = []
        for p in sorted((TEST_DIR / cls_name).iterdir())[:60]:
            img = Image.open(p).convert("L")
            x = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(x).argmax(dim=1).item()
            if pred == cls_idx:
                picks[cls_idx].append(p)
            if len(picks[cls_idx]) >= 2:
                break

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for row, cls_idx in enumerate(range(len(CLASS_NAMES))):
        for col, p in enumerate(picks[cls_idx]):
            img = Image.open(p).convert("L")
            x = transform(img).unsqueeze(0).to(device)
            cam_map, pred_idx = cam.generate(x)

            ax = axes[row][col]
            ax.imshow(img.resize((IMAGE_SIZE, IMAGE_SIZE)), cmap="gray")
            ax.imshow(cam_map, cmap="jet", alpha=0.4)
            ax.set_title(f"true: {CLASS_NAMES[cls_idx]}   pred: {CLASS_NAMES[pred_idx]}")
            ax.axis("off")

    out_path = FIGURE_DIR / "gradcam_examples.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
