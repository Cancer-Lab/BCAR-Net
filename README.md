# BCAR-Net

**Boundary-aware Cross-scale Aggregation and Retention Network for breast tumour segmentation and classification**

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/ecb6450b-d860-4c04-ad1d-e5bac451d37d" />

**Boundary Aware Spatial Interaction Module (BSIM)**

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/6d397e6b-72e4-43c2-ac70-09b492ed3116" />

**Adaptive Lesion Retention Module (ALRM)**

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/b8606d4c-4fb5-46da-9b03-17f94964d544" />

**Gated Cross-scale Aggregation Module (GCAM)**

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/fc2afce3-1952-431c-afad-40b3da9c28f1" />

**Joint Multi-task Prediction Module (JMPM)**

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/5edaf7e0-eb70-4e57-a1a1-f2509a424051" />

This repository contains an executable PyTorch research implementation of the architecture described in the accompanying BCAR-Net manuscript: a CNN primary encoder, hierarchical window-attention Transformer encoder, BSIM, ALRM, GCAM, shared decoder, and joint segmentation/classification heads.


## Contents

```text
BCAR-Net/
├── bcar_net/
│   ├── model.py          # CNN/Swin encoders, BSIM, ALRM, GCAM, decoder, JMPM
│   ├── data.py           # CSV-based image/mask/label dataset
│   ├── losses.py         # Dice + label-smoothed classification loss
│   └── metrics.py        # segmentation and classification metrics
├── scripts/
│   ├── train.py          # patient-grouped train/validation/test workflow
│   ├── evaluate.py       # held-out evaluation
│   └── predict.py        # single-image inference
├── configs/default.json
├── docs/DATA_FORMAT.md
├── docs/EXPERIMENT_PROTOCOL.md
├── tests/test_model.py
├── requirements.txt
└── LICENSE
```

## 1. Environment

Python 3.10 or 3.11 is recommended. Install a PyTorch build appropriate for your CPU/CUDA environment using the official PyTorch installation selector, then install the remaining dependencies:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For GPU training, install the CUDA-enabled PyTorch wheel matching the installed CUDA runtime. The repository intentionally does not bundle pretrained weights or patient data.

## 2. Dataset preparation

Create a CSV manifest for each dataset. The CSV must contain these columns:

| Column | Meaning |
|---|---|
| `image` | Image path, absolute or relative to the CSV directory |
| `mask` | Binary lesion-mask path; leave empty for normal/no-lesion cases |
| `label` | Exactly `normal`, `benign`, or `malignant` |
| `modality` | Dataset modality label, e.g. `BUS`, `mammogram`, `MRI` |
| `patient_id` | Stable patient identifier used for grouped splitting |

See [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) for a CSV example, image requirements, masks, and recommended directory layout.

## 3. Train

From the repository root:

```bash
python scripts/train.py --csv data/your_dataset/manifest.csv --output runs/bcar_bus --epochs 100 --batch-size 4
```

The script creates a patient-grouped 70/15/15 split, applies augmentation only to training data, saves the best validation-loss checkpoint as `best.pt`, and records training history. Defaults are 224 × 224 grayscale input, SGD (momentum 0.9, weight decay 1e-4), initial learning rate 0.01, batch size 4, and up to 100 epochs. These are starting settings aligned with the manuscript's described protocol; they should be confirmed against the actual experimental plan and hardware.

For a different device:

```bash
python scripts/train.py --csv data/your_dataset/manifest.csv --device cpu
python scripts/train.py --csv data/your_dataset/manifest.csv --device cuda
```

## 4. Evaluate

Use a manifest containing only the held-out test patients. Do not evaluate on the training or validation patients.

```bash
python scripts/evaluate.py --csv data/your_test_set/manifest.csv --checkpoint runs/bcar_bus/best.pt --output runs/bcar_bus/test_metrics.json
```

## 5. Predict one image

```bash
python scripts/predict.py --image path/to/image.png --checkpoint runs/bcar_bus/best.pt --outdir prediction
```

This writes `prediction/mask.png` and prints class probabilities.

## 6. Architecture implementation notes

- **CNN encoder:** residual convolutional hierarchy, ResNet-18-inspired and reduced-width.
- **Transformer encoder:** hierarchical window and shifted-window self-attention stages, initialized from scratch.
- **BSIM:** depthwise spatial refinement and adaptive gating for boundary-sensitive feature interaction.
- **ALRM:** parallel dilated feature paths with a learned retention gate.
- **GCAM:** channel-aligned gated fusion of CNN and Transformer features at four scales.
- **Decoder:** progressive upsampling with skip connections.
- **Joint prediction:** sigmoid segmentation logits and three-class classification logits.

## 7. Reproducibility and reporting

For every run, archive: dataset version/accession and checksum where permitted; manifest and split patient IDs; software versions; GPU/CPU model; random seed; full command line; checkpoint; logs; and evaluation script output. Report mean ± standard deviation across patient-grouped folds or independent repeats, and report confidence intervals where appropriate. Keep a separate external test set untouched until final evaluation.


## Citation

If this implementation is used in a publication, cite the BCAR-Net manuscript (once its bibliographic details are final) and the relevant architecture/dataset sources.  See `docs/EXPERIMENT_PROTOCOL.md` for distinctions and limitations.

## License

The code is released under the MIT License. This license applies to this repository's original code only; it does not grant rights to third-party datasets, pretrained weights, papers, logos, or clinical images.
