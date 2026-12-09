# Chalfont external validation — analysis plan

**Status: pre-specified. Written 2026-10-20 before any Chalfont lateralization output had been read.**
The first complete pipeline run with the corrected validity rule (both mirror members must carry positive
CBF, `02_compute_zai.py::compute_asymmetry_map`, 2026-10-19) started 2026-10-20 10:15; the run that
preceded it was killed by a machine reset during step 2 and produced no patient or evaluation output.
This file is version-controlled so that the commit date documents the order of events.

## Question

Does the normative voxel-wise ASL asymmetry method, developed on 17 in-house patients and 180 HCP
controls, lateralize the clinically determined side in an independent cohort scanned on a different
vendor's sequence (GE eASL, Chalfont), with controls from the same scanner?

## Primary endpoint (one number)

| Element | Choice |
|---|---|
| Rule | production rule of `06_clinical_interpretation.py` (mesial-temporal priority, call strength) |
| Tier | clinical: \|zAI\| >= 4, >= 100 voxels. **Clarification 2026-10-20 (audit, before any output was read):** as implemented, clusters are formed at \|zAI\| >= 1.96 with >= 50 voxels in `02_compute_zai.py`; the tier keeps a cluster whose peak \|zAI\| >= 4 and whose extent at 1.96 is >= 100 voxels (`06_clinical_interpretation.py::_filter`). The endpoint is unchanged; its description is corrected. |
| Scope | 37 ROI pairs (3 subcortical + 34 Desikan–Killiany) |
| Perfusion map | transit-time-corrected CBF (`tc`) |
| Normative reference | pooled CH_ALL controls (`band_policy=all`) |
| Cohort | primary: QC technical failures out (`qc_exclusions.json`), flagged subjects kept |
| Patients | clinical lateralization L or R (B / unknown excluded from accuracy, kept in maps) |
| Metric | balanced accuracy (mean of L and R sensitivities); raw agreement with Wilson 95% CI; compared with the majority-side baseline; Bilateral / Unclear calls count as disagreement |

Code: `scripts/chalfont/evaluate_lateralization.py::PRIMARY_ENDPOINT`; written to
`external_chalfont/results_zscore/lateralization/eval_primary_endpoint.txt` and as the first block of
`eval_summary.txt`.

## Secondary endpoints (confirmatory, one each)

1. Direction-aware volume majority rule, clinical tier, 37-ROI scope: the rule selected post hoc on the
   in-house cohort (9/13). Same metric as the primary.
2. Control false-positive rate: fraction of healthy controls, scored leave-one-out as pseudo-patients,
   that receive a Strong or Moderate lateralizing call at the clinical tier, with Wilson 95% CI.

## Everything else is sensitivity analysis

Rule x tier x scope grid (5 rules x 4 tiers x 2 scopes), plain-flow CBF (`flow`), age-band references
(`specific`), group (lesional vs MRI-negative), lobe, QC-flagged sensitivity cohorts, post-surgical
exclusion, direction phenotype. Reported in a supplement; the word "accuracy" in the abstract refers to
the primary endpoint only.

## Wording commitments

- The reference standard is the clinical lateralization (resection side, lesion side or presurgical
  hypothesis); no post-surgical outcome is available, so the endpoint is **concordance**, not EZ accuracy.
  Reference-standard tiers (audit finding 4) to be added as a stratum before the results are written up.
- Results are reported with the majority baseline and lateralization counts (L:R) every time.
- Mirrored cluster pairs are counted once (`cluster_hemi == ez_side_pred`).

## Audit 2026-10-19 — status of findings

| # | Finding | Status |
|---|---|---|
| 1 | one-sided non-positive CBF saturates zAI | fixed in `02` (both members > 0), regression test added; in-house rerun started 2026-10-20 (`symreg/run_sym_pipeline.sh`) |
| 2 | no pre-specified endpoint | this file + `PRIMARY_ENDPOINT` block (2026-10-20) |
| 3 | fixed atlas vs individual GIF anatomy | open: planned as a sensitivity analysis (atlas ∩ warped GIF GM) |
| 4 | reference standard presumed | open: `reference_tier` column + stratum |
| 5 | QC exclusions not enforced in 01/02 discovery | fixed 2026-10-20: `dataset_config.configure()` prunes `qc_exclusions.json` IDs from every band before 01/02 see the table (`load_chalfont_groups(excluded=...)`, test in `tests/test_dataset_config.py`) |
| 6 | direction inference depends on global CBF | open: add GM-CBF z per subject; normalised variant |
| 7 | `asl_quality.py` hemisphere label inverted | fixed 2026-10-20: left mask from the affine (world x < 0); `lr_gm_ratio` is now L/R; metrics regenerated; exclusions unchanged (symmetric bounds) |
| 8 | stale metadata (n=69 vs 66, prescan wording) | fixed 2026-10-20 (`groups.json` age_summary, `dataset_config.py` comment, `CITATION_MAP.md` section 1) |
| 9–12 | minor | open |

## Results (2026-10-20, written after the run; the plan above is unchanged)

| Endpoint | Result |
|---|---|
| Primary: production rule, clinical tier, 93 unilateral (43 L / 50 R) | 58/93 agree (62 %, Wilson 52–72 %); balanced accuracy 0.63; majority baseline 0.54; binomial p = 0.06 |
| Call strength | strong 16/20, moderate 29/46, weak 13/22, bilateral 0/5 |
| Secondary 1: in-house-selected direction-aware majority | 50/93 (0.54): did not replicate |
| Secondary 2: strong/moderate call in leave-one-out controls | 37/66 (56 %, 44–67 %); any lateralizing call 63/66 (95 %) |
| Calibration | controls 6.1 % (median 4.5 %), patients 9.6 % (median 7.5 %) of GM beyond \|zAI\| ≥ 1.96 |
| Strata | lesional 32/46 (0.69), MRI-negative 26/47 (0.55), temporal 33/49 (0.67), frontal 10/21 (0.47), resected 8/12 (0.67) |
| Sensitivity grid | no variant above 60/93 (temporal polarity flip, research tier, 0.64) |

Post hoc enhanced estimators (same cohort, `scripts/v2/`): regional temporal z 61/93 (0.65, AUC 0.69), calibrated calls 12/13 at 6 % control FP; smoothed z-mass 59/93, 8/8 calibrated; antisymmetric classifier 55–59/93 (no gain). Audit findings 3, 4, 6 and 9–12 remain open; see `docs/audit/METHODS_AUDIT_2026-10-20.md`.

## Update (2026-11-18, extended 2026-12-09): results on the re-estimated ASL-to-T1 step

The rigid ASL-to-T1 fit of step 1 was re-estimated with a whole-head initialization and boundary-based registration (audit sections 14–15) and the
whole chain was re-run. The plan and the endpoint definitions above are unchanged; the table above is kept as first obtained.

| Endpoint | Result on the current matrices |
|---|---|
| Primary: production rule, clinical tier, 93 unilateral (43 L / 50 R) | 49/93 agree (53 %, Wilson 43–63 %); balanced accuracy 0.53; majority side 50/93 (0.54) |
| Call strength | strong 18/21, moderate 18/39, weak 13/28, bilateral 0/5 |
| Secondary 1: in-house-selected direction-aware majority | 49/93 (0.53): did not replicate |
| Secondary 2: strong/moderate call in leave-one-out controls | 44/66 (67 %, 55–77 %); any lateralizing call 94 % |

Post hoc estimators on the current matrices: control-referenced regional index, z first, 65/93 (0.70, AUC 0.71), calibrated calls 12/14; LI-first
regional temporal z 60/93 (0.64, AUC 0.68), 12/14; smoothed z-mass 57/93 (0.61), 7/8; hippocampal volume first, then the regional index, 67/93 (0.72).
All post hoc statistics were selected on these 93 patients (`docs/audit/METHODS_AUDIT_2026-10-20.md`, sections 15 and 19).

## Update (2026-12-09): age-band reference (`specific`), the planned sensitivity analysis

The plan lists age-band references as a sensitivity analysis. It was run at two scales. The pooled CH_ALL reference remains the primary
one, as planned; the plan and the endpoint definitions above are unchanged.

**Regional and 8-mm voxel scale.** `python scripts/audit/ai_definitions.py --age` writes `ez_analysis_mdt/audit/ai_definitions/age_reference.csv`,
`age_reference_per_subject.csv` and `age_reference_diagnostics.csv` (test `test_age_reference_bands_and_age_adjustment_do_not_change_the_external_result`).
Bands: CH_20_39, 29 controls for 60 patients; CH_40_59, 27 controls for 19 patients. 14 patients (13 without a recorded age, one aged 19) and
10 controls keep the pooled reference. A third reference adjusts the control mean linearly for age.

| Statistic (patients lateralized by sign of 93, balanced accuracy; majority side 50/93, 0.54) | Pooled (primary) | Age bands | Age-adjusted |
|---|---|---|---|
| Z-first regional index, 37 pairs | 65 (0.70) | 62 (0.66) | 60 (0.63) |
| its calibrated calls, correct / made | 12/14 | 11/13 | 15/16 |
| LI-first regional statistic, temporal pairs | 60 (0.64) | 62 (0.66) | 59 (0.63) |
| LI-first regional statistic, 37 pairs | 61 (0.65) | 62 (0.66) | 59 (0.63) |
| Hippocampal volume first, then the z-first index | 67 (0.72) | 65 (0.70) | 64 (0.68) |
| Smoothed voxel-wise mass, 8 mm | 57 (0.61) | 59 (0.63) | not computed |

The side changes in 3–9 of 93 patients, all near-ties. No change is significant (smallest exact McNemar p = 0.18), and 93 patients cannot
show equivalence. In the controls gray-matter CBF falls by 7 % per decade (Spearman ρ = −0.52), but the laterality index correlates with age
in 6 of 37 pairs; the control SD of the index is 0.36 at 20–39 y against 0.92 from 40 y. The z-first index is best quoted as 60–65 of 93; with
age-matched controls it equals the LI-first statistics.

**Full resolution, pre-specified rule.** `bash scripts/chalfont/run_chalfont_pipeline.sh tc specific` writes `external_chalfont/results_zscore_bands/`;
the primary-endpoint block is in `external_chalfont/results_zscore_bands/lateralization/eval_primary_endpoint.txt`. Result of the rule under the
age-band reference:

The pre-specified cluster rule (clinical tier) agrees in **56 of 93** (balanced accuracy 0.61; left 29 of 43, right 27 of 50) under the age bands against **49 of 93** (0.53) pooled: 20 calls change, 13 gained and 6 lost (exact McNemar p = 0.17). Healthy controls given a strong or moderate call fall from 44 to 37 of 66 (67 % to 56 %) and hyperperfusion-dominant patient maps from 24 to 16. The rule moves more than any regional statistic, in the direction the global offset predicts, but 56 of 93 is not above the majority side (50 of 93; exact one-sided p = 0.13; 59 needed) and more than half of the controls still receive a call. The pooled reference stays primary (pre-specified; the change is not significant).

Details: `docs/audit/METHODS_AUDIT_2026-10-20.md`, section 21.
