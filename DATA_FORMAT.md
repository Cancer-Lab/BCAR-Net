# Dataset manifest and preprocessing

## Recommended directory layout

```text
data/
└── example_dataset/
    ├── images/
    │   ├── case_0001.png
    │   └── case_0002.png
    ├── masks/
    │   ├── case_0001.png
    │   └── case_0002.png
    └── manifest.csv
```

Paths in the CSV are resolved relative to the directory containing that CSV. Absolute paths are also accepted.

## CSV schema

```csv
image,mask,label,modality,patient_id
images/case_0001.png,masks/case_0001.png,benign,BUS,patient_0001
images/case_0002.png,masks/case_0002.png,malignant,BUS,patient_0002
images/case_0003.png,,normal,BUS,patient_0003
```

- `image`: one 2-D image per row. The loader converts it to grayscale and resizes to 224 × 224 using bilinear interpolation.
- `mask`: binary lesion mask aligned with the image. The loader resizes masks with nearest-neighbour interpolation and binarizes all nonzero pixels. For normal cases with no lesion, leave this cell empty; the loader uses an all-background mask.
- `label`: lowercase `normal`, `benign`, or `malignant` (case-insensitive).
- `modality`: descriptive metadata only in this version; one model is trained on the rows in a given manifest. Do not imply that this code performs calibrated multimodal image registration or fuses different modalities from the same patient.
- `patient_id`: patient-level grouping key. Do not use image IDs here when a patient has multiple images.

Images must be readable by Pillow. The loader currently assumes 8-bit grayscale-compatible images and does not perform modality-specific DICOM rescale, MRI normalization, mammography windowing, ultrasound despeckling, or physical-spacing correction. Convert images using a documented, consistent preprocessing pipeline before training. Keep original images and masks unchanged and version all derived files.

## Dataset-specific considerations

- **BUS:** record source, probe/device if available, image dimensions, lesion mask provenance, and patient identity.
- **Mammography/CBIS-DDSM:** keep view and laterality metadata outside public identifiers; ensure image and mask refer to the same view and coordinate frame.
- **MRI/RIDER:** document sequence, slice selection, image orientation, voxel spacing, and whether 2-D slices from one patient are grouped together. This repository's baseline loader is 2-D; it is not a 3-D volumetric model.

The repository does not contain Private BUS, STU-Hospital, CBIS-DDSM, RIDER MRI, or private MRI data. Obtain them through their respective authorized sources and follow their access and redistribution conditions. Never commit private patient data, DICOM headers containing identifiers, consent forms, or access credentials.
