# AsymmetryAnalysis

**Open-source toolkit for arterial spin labeling (ASL) perfusion asymmetry analysis in drug-resistant focal epilepsy.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Status: Beta](https://img.shields.io/badge/Status-Beta-orange.svg)]()

## Table of contents

- [What this is](#what-this-is)
- [Main findings on the development cohort](#main-findings-on-the-development-cohort)
- [Two analysis pipelines](#two-analysis-pipelines)
- [Symmetric-template registration](#symmetric-template-registration)
- [Direction-of-abnormality inference](#direction-of-abnormality-inference)
- [Mirrored cluster pairs](#mirrored-cluster-pairs)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Full pipeline walkthrough](#full-pipeline-walkthrough)
- [Validation analyses](#validation-analyses)
- [External validation (Chalfont)](#external-validation-chalfont)
- [Enhanced estimators (v2)](#enhanced-estimators-v2)
- [Methods audit](#methods-audit)
- [Memory-safe execution](#memory-safe-execution)
- [Data layout](#data-layout)
- [Results layout](#results-layout)
- [Asymmetry indices (15)](#asymmetry-indices-15)
- [Thresholding methods (13)](#thresholding-methods-13)
- [Reporting tiers and the 37-region clinical scope](#reporting-tiers-and-the-37-region-clinical-scope)
- [Interactive viewer](#interactive-viewer)
- [Limitations](#limitations)
- [How to cite](#how-to-cite)
- [References](#references)
- [License](#license)

## What this is

AsymmetryAnalysis quantifies left-right perfusion asymmetry from ASL MRI and compares it with a healthy normative cohort, to support lateralization of the epileptogenic zone (EZ) in presurgical evaluation. It is a research tool. Its output is one input to multidisciplinary-team (MDT) review and must not be used alone to choose the side of surgery.

It is the companion code for the manuscript *Normative regional and voxel-wise arterial spin labeling asymmetry for lateralizing the epileptogenic zone in drug-resistant focal epilepsy* (in preparation). The manuscript itself is not part of this repository.

## Main findings on the development cohort

Cohort: 17 adults (13 with a unilateral EZ hypothesis: 8 left, 5 right) and 180 healthy controls.

| Analysis | Result |
|---|---|
| Calibration, gray matter with \|zAI\| ≥ 1.96 | 31% in standard MNI space; 12.6% after symmetric registration; 6.9% for controls (leave-one-out) |
| Regional pipeline, best aggregation | AUC 0.60 (95% CI 0.28–0.90); 8/13 under leave-one-out, equal to always predicting left |
| Voxel-wise primary rule, clinical tier | 7/13 agree with MDT; balanced accuracy 0.55 (always left: 8/13, 0.50) |
| Best voxel-wise rule of all tested | 8/13; balanced accuracy 0.61 |
| Control-referenced regional index, z first (post hoc; formulas below) | 9/13 by sign; balanced accuracy 0.68; one calibrated call, incorrect |
| Hyperperfusion-dominant patients | 3 of 13, but the class tracks each patient's global CBF offset from the control band (ρ = 0.87), so it is an artefact of off-site controls, not a phenotype |
| Noise budget | control SD of the voxel-wise AI is 55–70% in gray matter at 0.8 mm, so \|zAI\| ≥ 4 is unreachable at a typical voxel; region means give 9–10% (AI units) |

In this cohort no rule lateralized better than chance once the left-sided majority is taken into account. The 2026-10-20 audit (`docs/audit/METHODS_AUDIT_2026-10-20.md`) explains why: the voxel-wise test has no sensitivity to physiological asymmetries (10–20%), the direction class measures a global offset, and the sample cannot resolve a 0.65-vs-0.54 difference. The external cohort below shows what does work.

### External cohort (Chalfont, 99 patients, 66 same-scanner controls)

| Analysis | Result |
|---|---|
| Pre-specified voxel-wise rule, clinical tier | 49/93 unilateral patients (balanced accuracy 0.53; majority side 50/93), and 67% of healthy controls scored leave-one-out receive a strong or moderate call |
| Control-referenced regional index, z first (v2, post hoc) | 65/93 by sign (0.70; AUC 0.71); calibrated to a 5% control false-positive rate: 14 calls, 12 correct |
| Regional LI-first temporal statistic (v2) | 60/93 by sign (0.64; AUC 0.68); 14 calibrated calls, 12 correct |
| Smoothed voxel-wise z-mass (v2) | 57/93 by sign (0.61); 8 calibrated calls, 7 correct |
| Hippocampal volume asymmetry first, regional index otherwise (post hoc) | 67/93 (0.72) |

The regional index and the sequential rule were chosen on these 93 patients; they are in-sample estimates. With age-matched instead of pooled controls the index agrees in 60–62 of 93 patients, the same as the LI-first statistics, so it is best quoted as 60–65 of 93 (see [Enhanced estimators](#enhanced-estimators-v2)).

## Two analysis pipelines

| | **Pipeline A: regional** | **Pipeline B: voxel-wise** |
|---|---|---|
| **Input** | Mean CBF in 37 homologous region pairs | Voxel-wise CBF after symmetric registration |
| **Statistic** | 15 asymmetry indices, 9 aggregation methods | Asymmetry z-score (zAI) against age-band controls |
| **Output** | One lateralization score per patient | Thresholded zAI maps, cluster reports, patient report |
| **Direction** | Direction-blind | Each cluster classed hypo- or hyperperfused |

### Control-referenced regional index (z first, post hoc)

The two pipelines above compare the two sides first. The regional index of `scripts/v2/analyze_v2.py` (`z_first_index`) reverses the order: each side is referenced to the controls, and the sides are compared afterwards.

```
z_s,i   = (CBF_s,i - mu_s,i) / sigma_s,i           each side s in {L, R} of region pair i against the controls
P_s,i   = Phi(z_s,i)                               control percentile (standard normal distribution function)
AI_z,i  = (P_L,i - P_R,i) / (P_L,i + P_R,i)        then the two sides
z_AIz   = mean over the 37 pairs of (AI_z,i - mu_AIz,i) / sigma_AIz,i     z against the controls' own AI_z
side    = left if z_AIz < 0, right otherwise; calibrated call only if |z_AIz| >= 95th percentile of leave-one-out controls
```

The direct ratio (z_L - z_R) / (z_L + z_R) is not used: its denominator changes sign when both sides lie below the control mean, which inverts the index; the percentile keeps it positive.

The same order was also applied per voxel `v` and its mirror `v~` on the 8-mm smoothed maps (`scripts/audit/ai_definitions.py`, definition `zphi_raw`):

```
z(v)     = (CBF(v) - mu(v)) / sigma(v)              each voxel against the controls
P(v)     = Phi(z(v))
AI_z(v)  = (P(v) - P(v~)) / (P(v) + P(v~))          then the voxel and its mirror
z_AIz(v) = (AI_z(v) - mu_AIz(v)) / sigma_AIz(v)     z against the controls' own AI_z; hypoperfused z-mass per hemisphere as for zAI
```

At the voxel scale the order makes no detectable difference: 59/93 (balanced accuracy 0.63) against 57/93 (0.61) for the asymmetry-first map on the external cohort (4 patients gained, 2 lost, exact McNemar p = 0.69), 9 against 8 of 13 in-house; the production voxel-wise pipeline (`02_compute_zai.py`) keeps the asymmetry-first zAI.

## Symmetric-template registration

The voxel asymmetry index compares each voxel with its mirror across the midline. This is valid only if homologous structures sit at mirror-symmetric positions, which MNI152 does not guarantee. Every subject is therefore registered (FSL flirt + fnirt) to a study-specific template built as the average of the mean control T1 and its left-right flip (`symreg/`). Without this step, about 31% of gray matter exceeds |zAI| ≥ 1.96 in every patient.

## Direction-of-abnormality inference

An asymmetry index cannot tell left hyperperfusion from right hypoperfusion. For each cluster, `02_compute_zai.py` compares both hemispheres with the control perfusion mean and SD:

```
z_A = median perfusion z-score over the cluster (hemisphere A)
z_B = median perfusion z-score over its mirror (hemisphere B)

|z_A| >= 2 and |z_B| < 2   -> hypo or hyper on A   -> predicted side A
|z_B| >= 2 and |z_A| < 2   -> hypo or hyper on B   -> predicted side B
both >= 2                  -> mixed                -> flagged for review
neither >= 2               -> subtle               -> larger |z| side, low certainty
```

The predicted side is the deviating hemisphere, whether the deviation is hypo- or hyperperfusion. The direction class is reported for every cluster so that the MDT can weigh it against seizure timing and histology.

## Mirrored cluster pairs

The zAI map is antisymmetric: zAI at a voxel equals minus zAI at its mirror. Every abnormality therefore appears as two clusters, one in each hemisphere, with opposite sign, the same direction class and the same predicted side. Counts and votes must use one member per pair (rows where `cluster_hemi == ez_side_pred` in the cluster report). Rules that assign a side from the sign of the asymmetry alone cancel out if both members are counted.

## Installation

```bash
git clone https://github.com/aminjalali-research/AsymmetryAnalysis
cd AsymmetryAnalysis
pip install -e .
```

Requirements: Python ≥ 3.10 with NumPy, SciPy, pandas, nibabel, matplotlib, seaborn, scikit-learn and openpyxl (see `requirements.txt`). **FSL** (flirt, fnirt) is required for the symmetric registration in `symreg/`. Optional: FSLeyes for `interactive_viewer.py`; [HCP-ASL](https://github.com/physimals/hcp-asl) to produce the CBF maps from raw data.

Assumptions: every subject has been processed with HCP-ASL into MNI152 space at 0.8 mm, with a FreeSurfer `aparc+aseg.nii.gz`; patient demographics (ID, AGE, SEX) are in `clinical_spreadsheet.xlsx`.

## Quickstart

```bash
# Pipeline B (voxel-wise), symmetric space
python symreg/build_sym_template.py            # once: build the symmetric T1 template
python symreg/make_jobs.py full | tr '\t' ' ' | \
  xargs -P 8 -L 1 bash symreg/reg_subject.sh     # register 197 subjects (FSL flirt + fnirt)
scripts/run_capped.sh sym 34G symreg/logs/run.out -- bash symreg/run_sym_pipeline.sh   # 01 -> 02 (per band) -> 03 -> 06 -> thresholding, memory-capped
python symreg/check_full_calibration.py        # calibration check (target 5-15%)

# Pipeline A (regional)
python scripts/build_comprehensive_asymmetry.py   # per-patient ROI asymmetry tables
python 05_roi_discrimination.py                    # 15 indices x 9 aggregations, ROC

# Patient reports and cohort concordance
python 06_clinical_interpretation.py --patient P015
python 06_clinical_interpretation.py --all
```

## Full pipeline walkthrough

### Step 1: control normative database (`01_build_control_normative.py`)
Accumulates per-voxel perfusion mean and SD for an age band (Welford's algorithm) and z-scores each patient's perfusion against it.

```bash
python 01_build_control_normative.py --sym --rebuild-group               # all bands
python 01_build_control_normative.py --sym --group FM_20_39              # one band
```

### Step 2: asymmetry z-score (`02_compute_zai.py`)
Computes `AI(v) = 200 (CBF(v) − CBF(v̄)) / (CBF(v) + CBF(v̄))` per subject (v̄ = mirror voxel; defined only where both voxels have positive perfusion, since 2026-10-20), builds the control AI mean and SD (5% SD floor; the mirror max-pooling step in the code is a no-op because every AI map is exactly antisymmetric), and z-scores each patient. Clusters are formed at |zAI| ≥ 1.96 with ≥ 50 voxels; the reporting tiers in step 6 keep a cluster when its peak reaches the tier value and its extent at 1.96 reaches the tier size. Each run processes only the patients in the given band, so run it once per band.

```bash
for b in FM_20_39 FM_40_59 FM_60_79; do
  python 02_compute_zai.py --sym --rebuild --group $b
done
```

The cluster report includes `cluster_hemi`, `z_perf_cluster_side`, `z_perf_mirror_side`, `direction_class` and `ez_side_pred`.

### Step 3: gray-matter clinical maps (`03_clinical_maps.py`)
Masks zAI to gray matter within the 37-region clinical scope and writes lateralized maps.

```bash
python 03_clinical_maps.py --sym          # add --no-clinical-mask to keep all gray matter
```

### Step 4: figures (`04_publication_figures.py`)
Exploratory figures 10–16 (`python 04_publication_figures.py --sym`).

### Step 5: regional discrimination (`05_roi_discrimination.py`)
Reads `results_analysis/<PID>/<PID>_comprehensive_asymmetry_analysis.csv` and evaluates 9 aggregation methods against the MDT labels in `ez_ground_truth.py` (13 unilateral patients). Bilateral and unclear cases are scored by asymmetry magnitude, not forced onto a side.

### Step 6: patient report (`06_clinical_interpretation.py`)
Applies a reporting tier (default |zAI| ≥ 4, ≥ 100 voxels), restricts clusters to the 37-region scope, assigns sides with the direction rule, and writes a text and JSON report per patient plus `results_zscore/clinical/cohort_concordance.csv`.

```bash
python 06_clinical_interpretation.py --all
python 06_clinical_interpretation.py --all --peak-threshold 5 --size-threshold 200
```

## Validation analyses

| Script | Purpose |
|---|---|
| `scripts/clinical_stratified_analysis.py` | Decision rule × spatial scope × threshold tier; balanced accuracy; clinical strata; agreement between pipelines |
| `scripts/regional_loocv.py` | Leave-one-out accuracy of the regional scores |
| `scripts/aggregation_separability.py` | Paired bootstrap of AUC differences between aggregation methods |
| `scripts/per_index_discrimination.py` | ROC of each of the 15 indices |
| `scripts/rerun_thresholding_methods.py` | Coverage and cluster counts of the 13 thresholding methods |
| `symreg/check_full_calibration.py` | Gray-matter fraction with \|zAI\| ≥ 1.96 per patient |
| `scripts/v2/multimetric_comparison.py` | Call rate, PPV, per-side sensitivity, balanced accuracy, AUC, LR+, κ, control false-positive rate, strata and the call-rate × PPV Pareto front for every method |
| `scripts/audit/voxel_noise_budget.py [fwhm]` | Control SD of the asymmetry by region and scale (voxel, smoothed, regional) |
| `scripts/audit/regional_normative_prototype.py` | Regional LI SD per band and leave-one-out false positives |

Always report balanced accuracy and the majority-class baseline alongside the number of correctly lateralized patients, and never rank methods on one metric.

## External validation (Chalfont)

`dataset_config.py` adds `--dataset chalfont` to steps 01, 02, 03 and 06. The external cohort (3 T GE multi-delay eASL, transit-time-corrected CBF; 66 controls and 99 patients after a pre-specified quality rule) is registered to the same symmetric template; gray matter and the 37 region pairs come from a fixed template atlas (`scripts/chalfont/build_template_atlas.py`) because no FreeSurfer parcellation exists. The analysis plan with the primary endpoint was written before any result was read (`scripts/chalfont/CHALFONT_PLAN.md`).

```bash
python scripts/chalfont/stage_chalfont.py            # subjects.csv, groups.json (no PII copied)
python scripts/chalfont/asl_quality.py               # pre-specified QC -> qc_exclusions.json
python scripts/chalfont/build_template_atlas.py      # fixed DK atlas in template space
bash scripts/chalfont/run_registration.sh            # ASL -> T1 (rigid: whole-head normmi fit refined by boundary-based registration), T1 -> T1_sym (flirt + fnirt)
scripts/run_capped.sh chalfont 52G external_chalfont/logs/run.out -- \
  env CHALFONT_JOBS=4 bash scripts/chalfont/run_chalfont_pipeline.sh tc all        # primary: pooled controls
# sensitivity analysis, after the primary chain has finished: 20-year control age bands
scripts/run_capped.sh chalfont-bands 52G external_chalfont/logs/run_bands.out -- \
  env CHALFONT_JOBS=4 bash scripts/chalfont/run_chalfont_pipeline.sh tc specific
```

Outputs go to `external_chalfont/results_zscore/` (gitignored), including `lateralization/eval_*.csv` with the primary endpoint, the rule × tier grid and the control false-positive rates. The age-band run writes the same files to `external_chalfont/results_zscore_bands/`; the pooled reference is the pre-specified primary one.

## Enhanced estimators (v2)

Added after the primary analysis and applied identically to both cohorts (`scripts/v2/`):

```bash
python scripts/v2/prep_subject_features.py --dataset inhouse    # ROI means + 8-mm smoothed maps on a mirror-symmetric 2.4-mm grid
python scripts/v2/prep_subject_features.py --dataset chalfont
python scripts/v2/analyze_v2.py --dataset chalfont               # z-first index (Z_*), LI-first z (R_*), smoothed z-mass, leave-one-out calibration
python scripts/v2/multimetric_comparison.py --dataset chalfont   # all metrics, Pareto front
python scripts/v2/multimetric_comparison.py --cross              # every method on both cohorts, baseline tests
python scripts/audit/ai_definitions.py --dataset both            # index forms and order of operations, regional and per voxel
python scripts/audit/volume_ai_chalfont.py --stat Z_all37        # hippocampal volume first, then the z-first index (sequential rule)
for d in inhouse chalfont; do python scripts/v2/prep_subject_features.py --dataset $d --roi-sd; done   # once: within-region voxel SD, needed by --cascade
python scripts/audit/ai_definitions.py --cascade                 # the three best-ranked in-house indices carried through every later stage
python scripts/audit/ai_definitions.py --age                     # external cohort: pooled controls vs 20-year age bands vs an age-adjusted reference
python scripts/v2/advanced_lateralization.py --dataset chalfont  # exploratory covariate model + antisymmetric classifier
```

Two regional statistics are computed, both against the controls of the same cohort and both negative when the left side is lower:

- **z-first index** (`Z_all37`, principal): each side of a region pair is z-scored against the controls, the two control percentiles are compared, and the result is z-scored against the controls' own index and averaged over the 37 pairs (formulas [above](#control-referenced-regional-index-z-first-post-hoc)).
- **LI-first statistic** (`R_temporal`, `R_mesial`, `R_all37`): the laterality index is taken first and then z-scored against the controls; mean over ten temporal, two mesial or all 37 pairs. It is always reported beside the z-first index.

A calibrated call is made only when the statistic exceeds the 95th percentile of the leave-one-out controls, so the false-positive rate is known before any patient is read. The z-first index was selected on the external cohort (post hoc): its gain over the LI-first statistic is 5 of 93 patients (exact McNemar p = 0.33) and a form chosen on half the patients reaches a balanced accuracy of 0.60 in the other half.

Two sensitivity analyses bound that result (both post hoc, external cohort, `ez_analysis_mdt/audit/ai_definitions/`):

- **Index choice** (`--cascade` → `index_cascade.csv`; test `test_index_cascade_top_three_indices_end_where_li_ends`): the three indices ranked best in-house (Glass's Δ, L − R, L/R), carried beside LI through every later stage, end where LI ends: 58–62 of 93 against 60–61 for the LI-first regional statistic, 61–63 against 65 for the z-first index, 63–66 against 67 with hippocampal volume first and 56–57 against 57 per voxel on the 8-mm maps (majority side 50 of 93; smallest paired exact McNemar p = 0.29). The CV ratio, which has the highest in-house AUC, reverses its orientation externally (32–40 of 93 as selected in-house). The form of the asymmetry index does not limit lateralization; the reference to same-scanner controls, regional averaging and the structural prior do.
- **Age of the controls** (`--age` → `age_reference*.csv`; test `test_age_reference_bands_and_age_adjustment_do_not_change_the_external_result`): in-house patients are compared with the 60 controls of their 20-year age band, external patients with all 66 controls pooled (pre-specified). With age bands applied externally (29 controls aged 20–39 y for 60 patients, 27 aged 40–59 y for 19; 14 patients and 10 controls keep the pooled reference) or with an age-adjusted reference (control mean linear in age), the z-first index agrees in 62 (balanced accuracy 0.66) and 60 (0.63) of 93 against 65 (0.70) pooled, the LI-first statistics in 59–62 (60–61 pooled), the sequential rule in 65 and 64 (67 pooled) and the 8-mm voxel mass in 59 with bands (57 pooled); the calibrated calls of the index are 11/13 and 15/16 correct (12/14 pooled). The side changes in 3–9 of 93 patients, all near-ties, and no change is significant (smallest p = 0.18; 93 patients cannot show equivalence either). Gray-matter CBF falls by 7 % per decade in the controls (ρ = −0.52), but the laterality index correlates with age in only 6 of 37 pairs; the spread of the index does depend on age (control SD 0.36 at 20–39 y, 0.92 from 40 y), so a reference range that widens with age would make the calibrated call equally strict at every age. The pooled reference stays primary; the z-first index is best quoted as 60–65 of 93 (majority side 50 of 93), and with age-matched controls it equals the LI-first statistics. The full-resolution voxel chain with age bands is `run_chalfont_pipeline.sh tc specific` (→ `external_chalfont/results_zscore_bands/`, primary-endpoint block in `lateralization/eval_primary_endpoint.txt`). The pre-specified cluster rule, re-run at full resolution against the age bands (`run_chalfont_pipeline.sh tc specific`), agrees in 56 of 93 (balanced accuracy 0.61) against 49 (0.53) pooled (13 gained, 6 lost, p = 0.17) and calls 37 of 66 controls against 44: the largest movement of any statistic, still not above the majority side (50 of 93).

## Methods audit

`docs/audit/METHODS_AUDIT_2026-10-20.md` records, with evidence, why the voxel-wise method cannot lateralize (noise budget, global-offset direction class, tier definition, no cluster null, no regional control reference), two independent code reviews, the enhanced estimators on both datasets, the multi-metric view and the recommended path (regional inference, same-scanner controls, calibrated thresholds, acquisition SNR, multimodal data, outcome-defined reference sides).

## Memory-safe execution

Per-subject jobs of steps 01–03 peak at 1–9 GB on the 0.8 mm grid (step 03 up to 23 GB on cluster-rich subjects). Launch long runs through `scripts/run_capped.sh <name> <MemoryMax> <log> -- <cmd>`: the job runs in its own systemd scope with a hard memory cap, no swap, pinned BLAS threads and detached from the terminal, so an out-of-memory condition kills one job, never the desktop session. Never run two pipelines at once. The external chain was last run with `CHALFONT_JOBS=4` and a 52 GB cap on a 64 GB machine; with 5 jobs, step 03 of two cluster-rich subjects was killed at the cap.

## Data layout

```
AsymmetryAnalysis/
├── Dataset/                    # 17 patients (P013–P030, P014 excluded)
│   └── P013/
│       ├── aparc+aseg.nii.gz
│       ├── T1w_acpc_dc_restore.nii.gz
│       └── P013_perfusion_calib_resampled_to_T1w.nii.gz   # MNI space despite the name
├── DatasetControls/            # 3 sex-pooled age bands, n = 60 each (HCP Aging/Development)
│   ├── FM_20_39/<ctrl_id>/{*_MNISpace_perfusion_calib_upsampled.nii.gz, aparc+aseg.nii.gz}
│   ├── FM_40_59/...
│   └── FM_60_79/...
├── symreg/                     # symmetric template, registration scripts, registered volumes
├── clinical_spreadsheet.xlsx   # ID, AGE, SEX
└── ez_ground_truth.py          # MDT labels (L, R, B, U) and certainty grades
```

Patient and control data are private and excluded from the repository (see `.gitignore`).

## Results layout

```
results_zscore/
├── groups/FM_<band>/           # perfusion mean/SD, consensus parcellation
├── patients/<PID>/             # perfusion z-score
├── asymmetry/
│   ├── groups/FM_<band>/       # AI mean/SD, brain mask
│   ├── patients/<PID>/         # zAI map, cluster report with direction columns
│   └── summary/                # thresholding comparison
└── clinical/<PID>/             # gray-matter maps and patient reports
results_analysis/               # per-patient regional asymmetry tables (Pipeline A input)
ez_analysis_mdt/                # regional ROC, LOOCV, stratified voxel-wise analyses
ez_analysis_mdt/v2/<dataset>/   # enhanced estimators: summary, strata, multimetric_comparison
v2_features/<dataset>/          # ROI means and smoothed maps (rebuild with scripts/v2/prep_subject_features.py)
external_chalfont/              # external cohort: metadata, atlas, sym_perf, results_zscore, results_zscore_bands (age-band sensitivity run) (all gitignored)
visual_analysis/                # figures and per-patient overlays
```

## Asymmetry indices (15)

Implemented in `src/calculator.py`, each with a primary statistical source.

| Category | Indices |
|---|---|
| Ratio-based | Laterality index (LI), absolute asymmetry index, percent difference, log ratio, coefficient of asymmetry |
| Baselines | Simple difference, ratio |
| Effect sizes | Cohen's *d*, Hedges' *g*, Glass's Δ |
| Within-patient distribution | z-score of LI, robust z-score of LI |
| Other | Coefficient-of-variation ratio, hyperperfusion ratio, normalized difference |

Several indices are monotone transforms of one another; seven signed indices give identical AUC.

## Thresholding methods (13)

Implemented in `src/thresholding.py`. The default is M11 (quality mask + TFCE). The comparison reports coverage and cluster counts only; it is not an accuracy ranking, because the MDT label gives a side and not a voxel-wise extent.

| ID | Method | Voxels tested | A voxel is retained if | Smallest cluster (voxels) |
|---|---|---|---|---|
| M1 | Fixed threshold | A | \|z′\| ≥ 1.64 | 50 |
| M2 | Quality mask and percentile | Q | \|z\| ≥ 90th percentile of \|z\| | 10 |
| M3 | False discovery rate | Q | p ≤ p\* (Benjamini–Hochberg, q = 0.05) | – |
| M4 | Bonferroni | Q | p ≤ 0.05 / N | – |
| M5 | Threshold-free cluster enhancement (TFCE) | A | TFCE of \|z′\| (E = 0.5, H = 2, height step 0.1) ≥ 95th percentile of its positive values | 10 |
| M6 | Random-field cluster extent | Q | \|z\| ≥ 85th percentile | k_min from the map's smoothness (α = 0.05), within 10–2000 |
| M7 | Permutation cluster extent | Q | \|z\| ≥ 85th percentile | 95th percentile of the largest cluster over 200 permutations of \|z\| across voxels |
| M8 | Gaussian mixture | A | posterior of the highest-mean component of a three-component mixture of \|z\| > 0.5 | 10 |
| M9 | Otsu threshold | A | \|z\| ≥ Otsu cut (256-bin histogram) | 10 |
| M10 | Random voxels (negative control) | A | one of the 3 % of voxels drawn at random | – |
| M11 | **Quality mask and TFCE** (default) | Q | as M5 on \|z\|, height step max\|z\| / 200 | 10 |
| M12 | Quality mask and Gaussian mixture | Q | as M8, fitted within Q | 10 |
| M13 | Quality mask and Otsu threshold | Q | as M9, computed within Q | 10 |

z = zAI; z′ = the map re-standardized to zero mean and unit SD over A; A = brain-mask voxels with a non-zero zAI; Q = the voxels of A where the CBF of
the voxel and of its mirror both exceed 10 % of the median CBF; p = 2[1 − Φ(\|z\| / σ₀)] with σ₀ = √(π/2) × the mean of the \|z\| values at or below
their median (a within-map noise scale, about 0.41 of the map SD under a Gaussian null, so M3 and M4 are liberal); clusters are 18-connected. The
table is transcribed from the code; the manuscript's Supplementary Table S3 carries the same rules with the coverage of each method.

## Reporting tiers and the 37-region clinical scope

| Tier | \|zAI\| | Cluster size | Volume (native 2.5-mm ASL voxels) |
|---|---|---|---|
| Research | ≥ 3 | ≥ 50 voxels | 26 mm³ (1.7) |
| Clinical (default) | ≥ 4 | ≥ 100 voxels | 51 mm³ (3.3) |
| Surgical | ≥ 5 | ≥ 200 voxels | 102 mm³ (6.5) |
| Native resolution | ≥ 4 | ≥ 610 voxels | 312 mm³ (20) |

The clinical tier matches the z > 4 operating point reported for symmetrized FDG-PET asymmetry maps (Aslam et al. 2022). As implemented, clusters are formed at |zAI| ≥ 1.96 with ≥ 50 voxels and a tier keeps a cluster whose peak reaches the tier value and whose extent at 1.96 reaches the tier size; the audit shows that at the native ASL noise level the clinical tier is reached only at tissue boundaries, coverage edges and cavities. The clinical scope is 37 region pairs: thalamus, hippocampus, amygdala and the 34 Desikan–Killiany cortical regions. Caudate, putamen and pallidum are excluded. zAI maps are stored unmasked; the scope is applied when reports are generated.

## Interactive viewer

`python interactive_viewer.py` opens a menu-driven FSLeyes interface (options 1–30, in the order of the Methods: inputs, regional LI, registration, AI and zAI, thresholding, direction, decision, post hoc, then the misdetected cases) with the symmetric template as the underlay for the symmetric-space maps; `--dataset chalfont` shows the external cohort (`external_chalfont/results_zscore/`, fixed template atlas). `docs/pipeline/08-interactive-viewer.md` lists, per question, the map or table to open without the viewer (per-patient montages, lateralization and localization CSVs, audit outputs).

## Limitations

- 17 patients (13 unilateral). Every AUC interval includes chance.
- The reference is the MDT hypothesis; only 5 patients have stereo-EEG or histopathological support, and follow-up is short.
- Controls are HCP Aging/Development data acquired at other sites with the same protocol. The 20–39 band has no controls aged 22–35 (30 aged ≤ 21, 30 aged ≥ 36).
- One patient (P024) was imaged after a temporal resection.
- The interval from the last seizure to imaging was not recorded, although it governs the direction of perfusion change.
- The symmetric template is study specific.
- The external cohort has no postoperative outcome; 52 of 99 reference sides are clinical hypotheses, and sex and age are unrecorded for part of it.
- At 0.8 mm the voxel-wise asymmetry test cannot detect asymmetries of the size reported in TLE; regional or smoothed inference is required (see the audit).

## How to cite

```bibtex
@unpublished{jalali2026asl,
  title   = {Normative regional and voxel-wise arterial spin labeling asymmetry for lateralizing
             the epileptogenic zone in drug-resistant focal epilepsy},
  author  = {Jalali, Amin and Rai, Aikam and Suppa Modrusan, Matthew and Mullett, Ada and
             Levy, Ron and Boisse Lomax, Lysa and Shukla, Garima and Winston, Gavin P.},
  note    = {Manuscript in preparation},
  year    = {2026},
  url     = {https://github.com/aminjalali-research/AsymmetryAnalysis}
}
```

## References

1. Aslam S, et al. Asymmetry index in anatomically symmetrized FDG-PET for improved epileptogenic focus detection in pharmacoresistant epilepsy. *J Neurosurg* 2022;138:828–836. doi:10.3171/2022.6.JNS22717
2. Boscolo Galazzo I, et al. Cerebral metabolism and perfusion in MR-negative individuals with refractory focal epilepsy assessed by simultaneous acquisition of 18F-FDG PET and arterial spin labeling. *NeuroImage Clin* 2016;11:648–657. doi:10.1016/j.nicl.2016.04.005
3. Didelot A, et al. Voxel-based analysis of asymmetry index maps increases the specificity of 18F-MPPF PET abnormalities for localizing the epileptogenic zone in temporal lobe epilepsies. *J Nucl Med* 2010;51:1732–1739. doi:10.2967/jnumed.109.070938
4. Gaxiola-Valdez I, et al. Seizure onset zone localization using postictal hypoperfusion detected by arterial spin labelling MRI. *Brain* 2017;140:2895–2911. doi:10.1093/brain/awx241
5. Gennari AG, et al. Lesion volume and spike frequency on EEG impact perfusion values in focal cortical dysplasia: a pediatric arterial spin labeling study. *Sci Rep* 2024;14:7601. doi:10.1038/s41598-024-58352-9
6. Han J, et al. Clinical utility of Z-score distribution mapping in epileptogenic zone localizations. *CNS Neurosci Ther* 2026;32:e70876. doi:10.1002/cns.70876
7. Kirk TF, et al. Arterial spin labelling perfusion MRI analysis for the Human Connectome Project Lifespan Ageing and Development studies. *Imaging Neurosci* 2025;3. doi:10.1162/imag_a_00444
8. Mattioli P, et al. Head to head comparison between arterial spin labelling MRI and [18F]FDG-PET in presurgical evaluation of epilepsy in children: the role of voxel-based asymmetry index analysis. *Neurol Sci* 2026. doi:10.1007/s10072-026-08891-y
9. Smith SM, Nichols TE. Threshold-free cluster enhancement. *NeuroImage* 2009;44:83–98. doi:10.1016/j.neuroimage.2008.03.061
10. Alsop DC, et al. Recommended implementation of arterial spin-labeled perfusion MRI for clinical applications. *Magn Reson Med* 2015;73:102–116. doi:10.1002/mrm.25197

## License

MIT, see [`LICENSE`](LICENSE).

---

**Funding.** Southeastern Ontario Academic Medical Organization (SEAMO) Innovation Fund (SEA-24-011).

**Acknowledgments.** We thank the patients, the epilepsy multidisciplinary team of Kingston Health Sciences Centre, and the Physimals group for the open-source [HCP-ASL](https://github.com/physimals/hcp-asl) pipeline.
