# Step 3: Clinical-Grade zAI Maps

> Part of the canonical voxel-based zAI pipeline (Pipeline B). Step 3 of 4. Produces clean, presentation-ready maps suitable for presurgical review.

## Purpose

Convert the raw whole-brain zAI maps from step 2 into clinically interpretable maps for presurgical planning. Three things change:

1. **Gray-matter masking.** The consensus parcellation is used to restrict zAI to the 34 paired cortical regions (Desikan–Killiany, FreeSurfer labels 1001–1035 / 2001–2035) plus 3 paired subcortical structures (thalamus, hippocampus, amygdala): the 37-pair clinical scope. Caudate, putamen and pallidum are excluded by policy; `--no-clinical-mask` keeps all gray matter. White matter, ventricles, and unlabeled voxels are zeroed. This addresses the known issue that ~70% of unmasked "significant" voxels lie in white matter (`CLAUDE.md` known-issues §3).
2. **Strict thresholding.** `|zAI| ≥ 3.0` (p < 0.003 two-tailed at the voxel level). Much more specific than the conventional `|z| ≥ 1.96` for the ~2.6 M voxels in our brain mask.
3. **Cluster-size filtering.** Minimum 50 voxels (~25.6 mm³ at 0.8 mm isotropic) using 18-connectivity. Removes scattered single-voxel noise; retains focal abnormalities.

Outputs include both a full gray-matter zAI map and a *lateralized* version showing only the dominant (more abnormal) side at each location — the cleanest view for unambiguous left-vs-right reading.

## Script

`03_clinical_maps.py` (canonical, at repo root)

## Inputs

- `results_zscore/asymmetry/patients/<pid>/<pid>_asymmetry_zscore.nii.gz` (from step 2)
- `results_zscore/groups/<group>/consensus_parcellation.nii.gz` (from step 1)
- `results_zscore/groups/<group>/brain_mask.nii.gz` (from step 1)

## Outputs

In `results_zscore/clinical/<pid>/`:

- `<pid>_clinical_zai_gm.nii.gz` — gray-matter-masked zAI (37-pair scope)
- `<pid>_clinical_zai_significant_clusters.nii.gz`, `<pid>_clinical_zai_cluster_labels.nii.gz` — surviving clusters, both members of each mirrored pair
- `<pid>_clinical_zai_left_dominant.nii.gz` / `<pid>_clinical_zai_right_dominant.nii.gz` — separated by sign (L > R / R > L)
- `<pid>_clinical_zai_lateralized_significant.nii.gz`, `<pid>_clinical_zai_lateralized_left_dominant.nii.gz` / `..._right_dominant.nii.gz` — the higher member of each pair only
- `<pid>_clinical_zai_cluster_report.csv`, `<pid>_clinical_zai_summary.json`, `<pid>_clinical_zai_montage.png`
- `<pid>_clinical_zai_unmasked_*` — the same set without the 37-pair mask (diagnostic)

These are the file names the current script writes (checked 2026-12-09); the earlier `hyper` / `hypo` names are no longer produced. The sign of zAI says which side is higher, not which side is abnormal; the direction class comes from step 2 (`direction_class`, `ez_side_pred`).

## Usage

```bash
python 03_clinical_maps.py --sym                                    # all patients, symmetric-template space (canonical)
python 03_clinical_maps.py --sym --patient P013                     # single patient
python 03_clinical_maps.py --sym --threshold 3.0 --min-cluster 50   # custom thresholds
python 03_clinical_maps.py --sym --no-clinical-mask                 # all gray matter instead of the 37-pair scope
```

Typical runtime: ~30 seconds per patient.

## What this step produces (relative to the manuscript)

- Backs the per-patient lateralized panels in Figure 13/14
- Provides the cluster reports cited in §3 Pipeline B results
- Outputs are what `interactive_viewer.py` options 15 (clinical maps), 19–21 and 24–25 display

## Dependencies

- Python: `numpy`, `scipy.ndimage` (for connected-component labeling), `pandas`, `nibabel`, `matplotlib`
- Data: `results_zscore/asymmetry/` and `results_zscore/groups/`
- Other scripts: `01_build_control_normative.py`, `02_compute_zai.py` must have been run

## Cross-references

- Manuscript section: §2.11 "Clinical-grade zAI maps"; §3 Pipeline B per-patient results
- Related canonical scripts: `02_compute_zai.py` (input), `04_publication_figures.py` (figures), `interactive_viewer.py` (display)
- Known issue addressed: `CLAUDE.md` known-issues §3 (white-matter noise)
