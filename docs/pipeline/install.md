# Installation & Environment Setup

> Get a working Python environment for the AsymmetryAnalysis pipeline. FSL is required for the symmetric registration; FSLeyes only for the interactive viewer.

## Python

Python ≥ **3.10** is required (`pyproject.toml`). Tested on 3.10 / 3.11.

```bash
# create an isolated environment (preferred)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

## Python packages

The canonical pipeline depends on:

```
numpy
scipy
pandas
nibabel
matplotlib
seaborn
scikit-learn      # ROC + LOOCV in 05_roi_discrimination.py
openpyxl          # reading clinical_spreadsheet.xlsx
```

If a `requirements.txt` or `pyproject.toml` is present at repo root, prefer it:

```bash
pip install -r requirements.txt          # if present
# or
pip install -e .                         # if pyproject.toml is present
```

Otherwise install the list above directly:

```bash
pip install numpy scipy pandas nibabel matplotlib seaborn scikit-learn openpyxl
```

## Data layout (must be in place before running step 1)

```
AsymmetryAnalysis/
├── Dataset/                      # 17 epilepsy patients (P013-P030, P014 excluded)
│   └── <pid>/
│       ├── aparc+aseg.nii.gz
│       ├── T1w_acpc_dc_restore.nii.gz
│       └── <pid>_perfusion_calib_resampled_to_T1w.nii.gz   # actually MNI space
├── DatasetControls/              # 180 healthy controls in three sex-pooled age bands of 60
│   └── FM_20_39/, FM_40_59/, FM_60_79/
│       └── <subj>/
│           ├── *_MNISpace_perfusion_calib_upsampled.nii.gz
│           └── aparc+aseg.nii.gz
└── clinical_spreadsheet.xlsx     # patient demographics (cols: ID, AGE, SEX)
```

All NIfTIs share MNI152 0.8 mm isotropic geometry (227×272×227). HCP-ASL preprocessing is upstream of this repository. The registration of every subject to the left-right symmetric template (`symreg/`, FSL flirt + fnirt) is part of it and must be run before the `--sym` pipeline.

## FreeSurfer (upstream — NOT invoked by this codebase)

The released codebase **consumes** FreeSurfer outputs (`aparc+aseg.nii.gz`); it does not run FreeSurfer itself. If you need to regenerate `aparc+aseg.nii.gz` for new subjects, install FreeSurfer (https://surfer.nmr.mgh.harvard.edu/) separately. For reproducing the manuscript with the existing 17 patients and 180 controls, FreeSurfer is **not** needed — the precomputed `aparc+aseg.nii.gz` files are part of the dataset.

## FSL & FSLeyes

FSL is required: `flirt` and `fnirt` for the symmetric registration (`symreg/`, `scripts/chalfont/run_registration.sh`) and FIRST for the hippocampal volumes of the external cohort (`scripts/audit/first_volume_ai.sh`). FSLeyes is needed only by the interactive viewer (`interactive_viewer.py`, every map view); `--png` needs only matplotlib.

```bash
# Linux example via the official FSL installer
# https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation
# Then ensure fsleyes is on PATH:
which fsleyes
```

If FSLeyes is unavailable, `interactive_viewer.py` will still print the exact command it *would* have run, so you can paste it into a machine that has it.

## Verify your environment

```bash
python3 -c "import numpy, scipy, pandas, nibabel, matplotlib, sklearn, seaborn; print('OK')"
python3 -c "import ast; ast.parse(open('01_build_control_normative.py').read()); print('canonical scripts parse OK')"
```

If both print, you are ready to follow [`quickstart.md`](quickstart.md).

## Troubleshooting

- **`nibabel` fails to load NIfTIs:** confirm `pip install nibabel` finished without errors and that the files are not corrupted (`nib-ls Dataset/P013/T1w_acpc_dc_restore.nii.gz`).
- **`seaborn-v0_8-darkgrid` style not found:** seaborn renamed builtin styles in v0.12; `pip install 'seaborn>=0.12'`.
- **`openpyxl` ImportError when reading `clinical_spreadsheet.xlsx`:** `pip install openpyxl` (not bundled with pandas).
- **`fsleyes` not found:** only matters for `interactive_viewer.py`; install FSL (above) or skip that script.

## Read next

- [`quickstart.md`](quickstart.md) for the minimal command sequence
- [`01-overview.md`](01-overview.md) for the full pipeline architecture
