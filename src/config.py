from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "split_patient"
MODEL_DIR = PROJECT_ROOT / "models" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = OUTPUT_DIR / "logs"
FIGURE_DIR = OUTPUT_DIR / "figures"

TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR = DATA_ROOT / "val"
TEST_DIR = DATA_ROOT / "test"

IMAGE_SIZE = 224
BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 3
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42
NUM_CLASSES = 2
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

MODEL_NAME = "resnet18"
BEST_MODEL_PATH = MODEL_DIR / "best_model.pth"
LAST_MODEL_PATH = MODEL_DIR / "last_model.pth"
HISTORY_PATH = LOG_DIR / "train_history.json"
CONFUSION_MATRIX_PATH = FIGURE_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = FIGURE_DIR / "roc_curve.png"
TRAIN_CURVES_PATH = FIGURE_DIR / "training_curves.png"
