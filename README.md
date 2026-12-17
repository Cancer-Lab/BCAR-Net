# BCAR-Net

**Boundary-aware Cross-scale Aggregation and Retention Network for breast tumour segmentation and classification**

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/ecb6450b-d860-4c04-ad1d-e5bac451d37d" />



This repository contains an executable PyTorch research implementation of the architecture described in the accompanying BCAR-Net manuscript: a CNN primary encoder, hierarchical window-attention Transformer encoder, BSIM, ALRM, GCAM, shared decoder, and joint segmentation/classification heads.

> **Research-integrity notice.** This repository is an implementation package, not evidence that the manuscript's provisional tables have been reproduced. The BCAR-Net performance and efficiency values currently shown in the manuscript are planning estimates, not measured results from this code. Do not present them as experimental findings. Run the code on legally obtained datasets, preserve patient-level separation, record the exact environment, and replace all provisional values with measurements before submission.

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

**Important:** Do not combine images from the same patient across train, validation, and test subsets. The supplied training script performs grouped splitting using `patient_id`. If a dataset has multiple views/slices per patient, patient-level grouping is essential. Dataset-specific permissions, terms of use, and any required data-use agreements remain applicable. Do not upload restricted/private clinical images or identifying metadata to a public GitHub repository.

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

The evaluation reports macro segmentation F1, Jaccard, precision, recall, HD95 (in pixel units unless physical spacing is added), and macro classification metrics/AUC. For MRI or any dataset with non-unit pixel spacing, modify the evaluation workflow to supply the correct physical spacing before reporting HD95 in millimetres. AUC is not defined if the test manifest lacks one or more classes.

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

The manuscript's conceptual module descriptions do not uniquely specify every tensor operation, channel count, normalization choice, or hyperparameter. The concrete choices in `bcar_net/model.py` are therefore an explicit executable realization of the proposed design, not a claim that these exact implementation details were experimentally established in the manuscript. In particular, the repository's compact Swin-style encoder is trained from scratch and is not a pretrained official Swin-Tiny checkpoint.

## 7. Reproducibility and reporting

For every run, archive: dataset version/accession and checksum where permitted; manifest and split patient IDs; software versions; GPU/CPU model; random seed; full command line; checkpoint; logs; and evaluation script output. Report mean ± standard deviation across patient-grouped folds or independent repeats, and report confidence intervals where appropriate. Keep a separate external test set untouched until final evaluation.

Do not copy numerical values from the manuscript's provisional tables into the repository as measured outputs. Recompute all tables, figures, confidence intervals, and efficiency measurements from actual model runs. Compare baselines under identical data partitions, preprocessing, and training budgets.

## Citation

If this implementation is used in a publication, cite the BCAR-Net manuscript (once its bibliographic details are final) and the relevant architecture/dataset sources. BTS-ST is a related reference architecture, not the source of the BCAR-Net modules. See `docs/EXPERIMENT_PROTOCOL.md` for distinctions and limitations.

## License

The code is released under the MIT License. This license applies to this repository's original code only; it does not grant rights to third-party datasets, pretrained weights, papers, logos, or clinical images.
