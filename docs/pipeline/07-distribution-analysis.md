# Methodology Aid: zAI Distribution Analysis

> Methodology validation script — not in the main pipeline data flow, but cited in the manuscript to justify threshold choices.

## Purpose

Summarize the voxel-wise distribution of each patient's control-referenced asymmetry z-score (zAI, symmetric-template space) to check calibration and to show where the reporting thresholds (1.96, 3, 4) fall on the data. For a calibrated normative model the fraction of voxels with |zAI| ≥ 1.96 should be about 5–15 % (cohort mean in gray matter 12.6 %; controls leave-one-out 6.9 %).

The script is a methodology aid: it does not feed into downstream pipeline scripts. Its outputs back the threshold-justification subsection of the manuscript and the threshold-comparison rows of the supplementary table.

## Script

`analyze_zai_distributions.py` (canonical, at repo root)

## Inputs

- `results_zscore/asymmetry/patients/<pid>/<pid>_asymmetry_zscore.nii.gz` (step 2 with `--sym`)
- `results_zscore/asymmetry/groups/<band>/brain_mask.nii.gz`

## Outputs

In `visual_analysis/` (as written by the current script; the earlier `results_voxel/` inputs and outputs no longer exist):

- `zai_distributions.png` — per-patient |zAI| histograms and the cohort survival curve
- `zai_distribution_summary.csv` — per patient: number of voxels, fraction with |zAI| ≥ 1.96 / ≥ 3 / ≥ 4, 99.9th percentile of |zAI|

## Usage

```bash
python analyze_zai_distributions.py                     # all patients
python analyze_zai_distributions.py --patients P013 P020
```

Typical runtime: ~30 seconds for all patients.

## What this step produces (relative to the manuscript)

- Supports the threshold-choice subsection of §2.11 / §2.12 (thresholding methodology)
- Backs the supplementary methodology figures (S2-style threshold comparison)
- Not used by `interactive_viewer.py`; the viewer prints the gray-matter calibration itself in its zAI view

## Dependencies

- Python: `numpy`, `pandas`, `nibabel`, `matplotlib`
- Data: `results_zscore/asymmetry/`
- Other scripts: `02_compute_zai.py --sym` must have been run

## Cross-references

- Manuscript section: §2.11–2.12 "Thresholding methodology"; supplementary figures
- Consumer: none (stand-alone calibration check; see also `symreg/check_full_calibration.py`)
- Related canonical scripts: methodology-only — does not feed steps 1–5
