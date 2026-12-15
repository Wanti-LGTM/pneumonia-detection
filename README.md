# Chest X-ray Pneumonia Detection

Binary classification of chest X-ray images (NORMAL vs PNEUMONIA) with a fine-tuned ResNet18.

This repo is a course project, and its focus is deliberately on **correct evaluation** rather
than on chasing a high accuracy number.

## Why this repo exists

The split that ships with the
[Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
dataset is **image-level**: a single patient can contribute images to both the training and the
test set. Measured on the official split, **59% of test images belong to patients that also
appear in the training set**, and the official validation set contains only 16 images.

A model can score well under those conditions by recognising *the patient* rather than the
disease. This repo does three things about it:

1. Measures the leakage instead of ignoring it.
2. Re-splits all 5855 images at **patient level**, so no patient crosses a split boundary.
3. Reports how much the number changes once the evaluation is honest.

| Split strategy | Test accuracy | Test AUC |
|---|---|---|
| Image-level (official split) | 0.8413 | 0.9619 |
| Patient-level (this repo, 2 runs) | **0.9715 / 0.9680** | **0.9920 / 0.9908** |

The image-level result is *worse*, not better. The reason is that a validation set contaminated
with patient overlap selects the wrong checkpoint: the model it picked scored 0.9834 on its
leaked validation set but only 0.8413 on the test set. Cleaning up the split improved the real
test accuracy by 13 points even though the validation number went *down*.

## Results

Patient-level split, test set n = 876, threshold 0.5:

Two independent runs of the same code on the same data (seed 42):

| Metric | Run 1 | Run 2 |
|---|---|---|
| Accuracy | 0.9715 | 0.9680 |
| Precision | 0.9756 | 0.9787 |
| Recall | 0.9836 | 0.9755 |
| F1 | 0.9796 | 0.9770 |
| ROC AUC | 0.9920 | 0.9908 |

The two runs differ by 0.35 points on accuracy and 0.0012 on AUC, which is run-to-run noise,
not a real difference: PyTorch's multi-threaded CPU reductions are not bitwise deterministic
even with a fixed seed, and `cudnn.deterministic` only covers GPU. Treat anything below roughly
±0.4 accuracy points as noise.

Confusion matrix of run 2 (rows: true, columns: predicted):

|  | NORMAL | PNEUMONIA |
|---|---|---|
| NORMAL | 252 | 13 |
| PNEUMONIA | 15 | 596 |

In a screening context recall matters more than precision: missing a pneumonia case is more
costly than a false alarm. Recall is 0.9755-0.9836 across the two runs (10-15 missed out of 611).

## Data split

All 5855 images from 2790 patients, re-split by patient ID with a fixed seed (42):

| Split | NORMAL | PNEUMONIA | Total | Patients |
|---|---|---|---|---|
| train | 1078 | 3021 | 4099 | 1932 |
| val | 239 | 641 | 880 | 452 |
| test | 265 | 611 | 876 | 406 |

Patient IDs are parsed from the filenames (`person1946_bacteria_4874.jpeg` → `person1946`,
`IM-0115-0001.jpeg` → `IM-0115`).

## Setup

Requires Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Download the Kaggle dataset and place the original split under `data/split/` with this layout:

```
data/split/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg
```

Then regenerate a patient-level split:

```bash
python scripts/split_by_patient.py           # preview only
python scripts/split_by_patient.py --run     # writes data/split_patient/
```

The script refuses to write anything if its own leakage self-check finds a patient crossing
splits.

## Usage

```bash
python -m src.train                          # train, writes models/checkpoints/best_model.pth
python -m src.evaluate                       # test-set metrics, writes outputs/logs/metrics_summary.json
python -m src.predict --image path/to/xray.jpeg
```

Note: run scripts as modules (`python -m src.train`) so that the `from src.xxx import` layout
resolves.

## Training configuration

| | |
|---|---|
| Model | ResNet18, ImageNet-pretrained, final FC replaced |
| Input | 224×224, ImageNet normalisation, grayscale replicated to 3 channels |
| Augmentation | random horizontal flip, ±10° rotation |
| Loss | cross-entropy with class weights computed from training counts |
| Optimiser | Adam, lr 1e-4, weight decay 1e-4 |
| Batch size | 8 |
| Epochs | 3 |
| Hardware | CPU only |

Three epochs is not a tuned setting. The best checkpoint landed on epoch 1 with validation
accuracy essentially flat across all three (0.9705 / 0.9670 / 0.9693), so more training is the
obvious next experiment.

## Project structure

```
src/
  config.py               paths and hyper-parameters
  train.py                training loop, checkpointing
  evaluate.py             test-set evaluation, confusion matrix, ROC
  predict.py              single-image inference CLI
  datasets/               ImageFolder wrapper
  models/                 ResNet18 builder
  utils/                  metrics, plotting, transforms, seeding, logging, Grad-CAM
scripts/
  split_by_patient.py     patient-level re-split with leakage self-check
  resplit_val.py          earlier image-level validation re-split (superseded, kept for reference)
  visualize_gradcam.py    Grad-CAM overlay on a few test images
outputs/logs/             training history and metric summaries (committed on purpose)
```

## Known limitations

- Only 3 training epochs; the model has not been tuned.
- No early stopping or learning-rate schedule.
- Uses accuracy to select the checkpoint rather than a metric better suited to imbalanced
  screening (e.g. recall at a fixed precision, or F-beta).
- No Grad-CAM or other interpretability output yet.
- Trained on CPU, so the search over hyper-parameters is limited.

## Dataset

Kermany, D. S., Goldbaum, M., Cai, W., et al. "Identifying Medical Diagnoses and Treatable
Diseases by Image-Based Deep Learning." *Cell*, 172(5), 1122–1131 (2018).

The dataset is not included in this repository. Download it from Kaggle and follow its terms
of use.
