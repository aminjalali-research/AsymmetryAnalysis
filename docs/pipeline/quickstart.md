# Quickstart — Reproduce the Canonical Results (commands and expected values as of 2026-12-09)

> Run these commands in order to reproduce the manuscript's results from the released codebase. Assumes you have followed [`install.md`](install.md) and that FSL is on `PATH`.

## Prerequisites

1. Cloned this repository; Python ≥ 3.10 environment with the requirements installed
2. `Dataset/` (17 patients) and `DatasetControls/FM_*/` (3 bands × 60 controls) populated with HCP-ASL outputs and FreeSurfer `aparc+aseg`
3. `clinical_spreadsheet.xlsx` and `ez_ground_truth.py` at the repo root
4. FSL (flirt, fnirt) for the symmetric registration; FSLeyes only for `interactive_viewer.py`

## Memory rule

Every long run goes through `scripts/run_capped.sh <name> <MemoryMax> <log> -- <cmd>` (own systemd scope, hard memory cap, no swap, detached). Never run two pipelines at once; per-subject jobs of steps 01–03 peak at 1–9 GB (step 03 up to 23 GB on cluster-rich subjects), so the cap must leave room for several such jobs. The external chain was last run with `CHALFONT_JOBS=4` and a 52 GB cap on a 64 GB machine; with 5 jobs, step 03 of two cluster-rich subjects was killed at the cap.

## Pipeline B (voxel-wise, symmetric space)

```bash
python symreg/build_sym_template.py                                   # once: flip-symmetric T1 template
python symreg/make_jobs.py full | tr '\t' ' ' | xargs -P 8 -L 1 bash symreg/reg_subject.sh   # 197 subjects
scripts/run_capped.sh sym 34G symreg/logs/run.out -- bash symreg/run_sym_pipeline.sh         # 01 -> 02 (3 bands) -> 03 -> 06 -> thresholding
python symreg/check_full_calibration.py                               # GM % |zAI| >= 1.96 per patient (12.6 %; controls 6.9 %)
python scripts/clinical_stratified_analysis.py                        # rule x tier x scope grid, balanced accuracy
```

## Pipeline A (regional)

```bash
python scripts/build_comprehensive_asymmetry.py && python 05_roi_discrimination.py
python scripts/regional_loocv.py && python scripts/aggregation_separability.py
```

## External cohort (Chalfont) and enhanced estimators

```bash
python scripts/chalfont/stage_chalfont.py && python scripts/chalfont/asl_quality.py && python scripts/chalfont/build_template_atlas.py
bash scripts/chalfont/run_registration.sh
scripts/run_capped.sh chalfont 52G external_chalfont/logs/run.out -- env CHALFONT_JOBS=4 bash scripts/chalfont/run_chalfont_pipeline.sh tc all
for d in inhouse chalfont; do
  python scripts/v2/prep_subject_features.py --dataset $d
  python scripts/v2/analyze_v2.py --dataset $d
  python scripts/v2/multimetric_comparison.py --dataset $d
done
python scripts/v2/multimetric_comparison.py --cross          # every method on both cohorts
python scripts/audit/ai_definitions.py --dataset both        # index forms; z first per region and per voxel
python scripts/audit/volume_ai_chalfont.py --stat Z_all37    # hippocampal volume first, then the z-first index
for d in inhouse chalfont; do python scripts/v2/prep_subject_features.py --dataset $d --roi-sd; done   # once: within-region voxel SD, needed by --cascade
python scripts/audit/ai_definitions.py --cascade             # top three in-house indices through every later stage
python scripts/audit/ai_definitions.py --age                 # external cohort: pooled vs age-band vs age-adjusted controls
# full-resolution voxel chain with age bands (sensitivity analysis; start it only after the primary chain has finished):
scripts/run_capped.sh chalfont-bands 52G external_chalfont/logs/run_bands.out -- env CHALFONT_JOBS=4 bash scripts/chalfont/run_chalfont_pipeline.sh tc specific   # -> external_chalfont/results_zscore_bands/
```

## Figures and tests

```bash
python scripts/make_manuscript_figures.py      # main Figs 1-5 and the supplementary figures (writes to manuscript/figures/, private)
python -m pytest -q tests                      # 111 tests
```

## Expected runtime

| Stage | Time |
|-------|------|
| Registration (197 subjects, 8 parallel) | hours |
| Steps 01–06 in-house | ~40 min |
| Thresholding methods M1–M13 (permutation) | ~5.5 h, single process |
| Chalfont pipeline (99 patients) + pseudo-controls | ~1.5 h with 5 jobs; longer with the 4 jobs now used |
| v2 features + analysis, both cohorts | ~10 min |

## What to check

- `results_zscore/clinical/cohort_concordance.csv`: 7/13 agree at the clinical tier (balanced accuracy 0.55; always left 8/13, 0.50).
- `ez_analysis_mdt/v2/chalfont/summary.csv`: `Z_all37_sign` (z-first index) 65/93 (balanced accuracy 0.70; majority side 50/93, 0.54), `Z_all37` calibrated 14 called, 12 correct; `R_temporal_sign` (LI-first) 60/93 (0.64), `R_temporal` calibrated 14 called, 12 correct. `ez_analysis_mdt/v2/inhouse/summary.csv`: `Z_all37_sign` 9/13 (always left 8/13).
- `external_chalfont/results_zscore/lateralization/eval_primary_endpoint.txt`: 49/93, balanced accuracy 0.53 (majority side 50/93); controls strong/moderate 44/66.
- `ez_analysis_mdt/audit/ai_definitions/paired.csv`: z-first index against the LI-first statistics (11 gained / 6 lost against the temporal one) and, per voxel on the 8-mm maps, 59/93 against 57/93.
- `ez_analysis_mdt/audit/ai_definitions/index_cascade.csv`: the three best-ranked in-house indices reach 58–62/93 LI-first regionally (LI 60–61), 61–63/93 z-first (LI 65), 63–66/93 with hippocampal volume first (LI 67) and 56–57/93 per voxel on the 8-mm maps (LI 57); smallest paired exact McNemar p = 0.29; the CV ratio gives 32–40/93 in the orientation selected in-house.
- `ez_analysis_mdt/audit/ai_definitions/age_reference.csv`: z-first index 65 (pooled, balanced accuracy 0.70) / 62 (age bands, 0.66) / 60 (age-adjusted, 0.63) of 93; LI-first temporal 60 / 62 / 59; LI-first 37 pairs 61 / 62 / 59; sequential rule 67 / 65 / 64; 8-mm voxel mass 57 pooled, 59 with bands; calibrated calls of the index 12/14, 11/13, 15/16. No change is significant (smallest p = 0.18); the pooled reference stays primary.
- `external_chalfont/results_zscore_bands/lateralization/eval_primary_endpoint.txt`: the pre-specified cluster rule under the age-band reference, written by the `tc specific` run (sensitivity analysis only): 56 of 93 (balanced accuracy 0.61) against 49 (0.53) pooled, 13 gained / 6 lost (p = 0.17), controls with a strong or moderate call 37 of 66 against 44.

These are the values after the ASL-to-T1 step of the external cohort was re-estimated with boundary-based registration (2026-11-18); the earlier matrices gave 58/93 for the rule and 61/93 for the LI-first statistic.

## Read next

- [`01-overview.md`](01-overview.md), [`03-compute-zai.md`](03-compute-zai.md), [`09-clinical-interpretation.md`](09-clinical-interpretation.md)
- `docs/audit/METHODS_AUDIT_2026-10-20.md` for why the voxel-wise method fails and what the control-referenced regional estimators change
