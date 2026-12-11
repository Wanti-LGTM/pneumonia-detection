import argparse
from pathlib import Path

import torch
from PIL import Image

from src.config import BEST_MODEL_PATH, CLASS_NAMES
from src.models.resnet_classifier import build_resnet18
from src.utils.transforms import get_eval_transforms

def load_model(device):
    model = build_resnet18(num_classes=len(CLASS_NAMES)).to(device)
    state_dict = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model

def predict_image(image_path, model=None, device=None):
    image_path = Path(image_path)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is None:
        model = load_model(device)

    image = Image.open(image_path).convert("L")
    transform = get_eval_transforms()
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_idx = torch.argmax(probs).item()

    probabilities = {
        class_name: float(prob)
        for class_name, prob in zip(CLASS_NAMES, probs.cpu().tolist())
    }

    predicted_class = CLASS_NAMES[pred_idx]
    confidence = probabilities[predicted_class]

    return {
        "image_path": str(image_path),
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    result = predict_image(image_path)

    rounded_probs = {
        class_name: round(prob, 4)
        for class_name, prob in result["probabilities"].items()
    }

    print(f"Image      : {result['image_path']}")
    print(f"Prediction : {result['predicted_class']}")
    print(f"Confidence : {result['confidence']:.4f}")
    print(f"Probabilities: {rounded_probs}")

if __name__ == "__main__":
    main()
