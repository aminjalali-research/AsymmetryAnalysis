# Methods audit: why the asymmetry methods do not lateralize, and what to change

Date: 2026-10-20. Scope: Pipeline A (regional) and Pipeline B (voxel-wise zAI), in-house cohort (17 patients, 180 HCP controls), with the Chalfont external run as it completes. All numbers below were recomputed today from the current outputs unless a file is cited.

## 1. Verdict

The pipelines are not broken by a coding slip; they are **under-powered by design**. The voxel-wise normative test at 0.8 mm has a detection floor of roughly a 200 % left–right difference, far above the 10–20 % interictal hypoperfusion that ASL studies report in temporal lobe epilepsy. What survives the thresholds is edge, partial-volume, cavity and noise voxels in both hemispheres, so every rule built on top of those clusters reduces to a coin toss on a huge bilateral background. Two further confounds make the results look structured when they are not: a global CBF offset between patients and their control band drives the hypo/hyper "phenotype", and the regional pipeline never had a control reference at all.

## 2. Evidence that the methods fail (recap)

| Result | Value | Source |
|---|---|---|
| Voxel-wise primary rule, clinical tier | 7/13 agree, balanced accuracy 0.51; always-left 8/13, 0.50 | `ez_analysis_mdt/clinical_stratified_summary.csv` |
| Best of 40 rule × tier × scope combinations | 9/13, 0.64 (post hoc) | same |
| Regional best AUC | 0.60 (95 % CI 0.28–0.90); LOOCV 8/13 = baseline | `ez_analysis_mdt/regional_loocv.csv` |
| Cluster pairs per patient at the clinical tier | 129–400 (median 313); L and R volumes both in the tens of cm³ in every patient | `clinical_direction_profile.csv`, `clinical_production_rule_by_tier.csv` |
| Peak \|zAI\| | clipped at 20 in 15/17 patients | `results_zscore/clinical/cohort_concordance.csv` |
| Lobe with the largest assigned volume | frontal in 9/13 (largest lobe, not the hypothesis) | same |
| Calibration | 12.9 % of GM voxels at \|zAI\| ≥ 1.96 in patients vs 6.9 % in leave-one-out controls (nominal 5 %) | `symreg/check_full_calibration.py` |

## 3. Root causes, ranked

### 3.1 The voxel-wise noise budget makes realistic pathology undetectable (critical)

Control SD of the voxel-wise AI (percent units, band FM_40_59, 60 controls, symmetric space, `sd_asymmetry.nii.gz`):

| Region | SD of AI, median (p25–p75) | \|AI\| needed for z = 4 | control mean \|AI\| |
|---|---|---|---|
| Gray matter, 37-ROI scope | 58 % (49–68) | 231 % | 8 % |
| Hippocampus | 55 % (45–67) | 220 % | 7 % |
| Amygdala | 63 % (56–71) | 253 % | 7 % |
| Temporal cortex | 70 % (59–86) | 281 % | 10 % |

The 5 % SD floor binds in 0.1 % of GM voxels; it is irrelevant. An AI of 200 % means one side is near zero: only CSF/GM borders, coverage gaps, resection cavities (P024) and noise outliers reach the clinical tier. This is why the two "strong" calls are a post-resection cavity and a gross temporal-pole lesion, why 200–400 pairs survive per patient on both sides, and why zAI saturates at the ±20 clip.

The noise is intrinsic to voxel-level ASL (voxel CV ≈ 40 % gives SD(AI) ≈ 100·√2·CV ≈ 57 %); upsampling 2.5 mm data to 0.8 mm adds no information. Recomputing the control SD after smoothing the perfusion maps with a 6 mm FWHM Gaussian (20 controls) gives 22 % in GM, 20 % in the hippocampus and 29 % in temporal cortex, i.e. still an 80–115 % detection floor at z = 4 and ~40 % at z = 2. Voxel-wise z-scoring of ASL asymmetry cannot reach the 10–20 % effect size without far heavier aggregation (ROI level or ≥ 10 mm smoothing with a lower z and cluster-level inference).

With the 8 mm kernel used by the v2 estimator (`python scripts/audit/voxel_noise_budget.py 8`): GM 17 % (IQR 13–21), hippocampus 16 %, temporal cortex 23 %, i.e. a 67 % asymmetry for z = 4 and 34 % for z = 2.

Script: `scripts/audit/voxel_noise_budget.py [fwhm]`.

### 3.2 The direction rule measures the control band, not the patient (critical)

Per-patient mean perfusion z against the band (`results_zscore/patients/*/summary.json`):

| Band | Patients | mean z (range) | voxels with z > 2 | voxels with z < −2 |
|---|---|---|---|---|
| FM_20_39 | P013, P015, P016, P017, P019, P020, P026, P028, P029, P030 | +0.09 to +1.07 | 4–22 % | 0.4–2.6 % |
| FM_40_59 | P018, P021, P022, P023, P024, P027 | −0.56 to +0.34 | 2–7 % | 0.1–3.7 % |
| FM_60_79 | P025 | −0.08 | 5 % | 0.6 % |

The three hyperperfusion-dominant patients (P015, P029, P030) are young-band patients with mean z of +1.07, +0.66 and +0.80; the two most hypoperfusion-dominant (P023, P027) are mid-band patients with the most negative mean z (−0.32, −0.56). The per-side perfusion z (threshold 2) that classifies clusters as hypo or hyper is therefore driven by a whole-brain offset between the local scanner/cohort and the HCP band (site, calibration, the 22–35-year gap, antiseizure medication), not by focal pathology. Any absolute-CBF comparison needs a global normalization (e.g. CBF divided by the subject's GM mean) and, preferably, same-scanner controls.

### 3.2b The reported "tiers" are not the tiers the documents describe (critical, verified)

`02_compute_zai.py` forms clusters once, at |zAI| ≥ 1.96 with ≥ 50 voxels (module defaults; `symreg/run_sym_pipeline.sh` passes no threshold; every `*_asymmetry_summary.json` records `threshold: 1.96`). `06_clinical_interpretation.py::_filter` and `scripts/clinical_stratified_analysis.py::predict` then keep a 1.96-blob when its **peak** |zAI| ≥ 4 and its extent **at 1.96** ≥ 100 voxels. A "clinical-tier cluster" is therefore a blob of mostly 2–3 z voxels containing at least one voxel ≥ 4 (median |mean z| of clinical-tier clusters is 2.7). CLAUDE.md, the manuscript Methods and `scripts/chalfont/CHALFONT_PLAN.md` describe ≥ 100 contiguous voxels all ≥ 4, and `03_clinical_maps.py` draws the surgeon-facing maps at a voxel threshold of 3 with ≥ 50 voxels, so the maps and the reports use different cluster definitions. The Chalfont primary endpoint inherits the implemented (peak-based) definition; its description must be corrected before results are written up, and the thresholds re-derived on the control null.

### 3.3 No error control for cluster inference on an antisymmetric map (major)

Extent thresholds of 50/100/200 voxels at 0.8 mm are 1.6/3.3/6.6 native voxels, i.e. below the acquired resolution; no family-wise or false-discovery control is applied; and every cluster has an exact mirror, so the counts describe the noise field twice. With 6.9 % of control GM voxels beyond \|z\| ≥ 1.96 and ~1.3 M GM voxels, hundreds of supra-threshold clusters per control brain are expected, matching the 129–400 pairs per patient. A tier can only be called "clinical" once its false-positive rate in controls is known (leave-one-out pseudo-patients; implemented for Chalfont, pending for in-house).

### 3.4 The regional pipeline has no normative reference (major)

`05_roi_discrimination.py` fits index orientation and threshold on the 13 patients themselves (so an AUC of 0.5 is a floor) and never compares a patient's regional LI with the control distribution. Regional control LI statistics are cheap to compute from the same symmetric-space data (prototype in Section 5).

### 3.5 Residual systematic asymmetry after symmetric registration (minor)

Control mean \|AI\| is 7–10 % in GM even in symmetric space. The normative mean absorbs it, but registration error inflates the SD and the GM/CSF borders dominate the surviving clusters. Any voxel-wise variant needs GM-probability weighting or surface-based sampling rather than a hard parcellation mask.

### 3.6 Reference standard and sample (major, not fixable by code)

Thirteen unilateral patients with an 8:5 split give a 95 % interval of roughly ±0.27 on balanced accuracy; only 5 sides are invasively or histologically supported; 5 patients are MRI-negative, the group in which Rentzeperis et al. (2023) found no asymmetry; P024 is post-resection; seizure timing and medication were not recorded.

### 3.7 Implementation defects found today

- Steps 01–03 held a full 14-M-voxel mask per cluster (14.5 GB per step-01 job, 23 GB per step-03 job), which caused the out-of-memory session kills; step 01 is fixed with byte-identical outputs, patches for 02 and 03 are staged.
- Independent code review findings: see Section 6 (pending).

## 4. What the literature says works (PubMed-verified)

- Guo et al. 2015, J Magn Reson Imaging 42:1386 (doi:10.1002/jmri.24920): ROI AIs of hippocampal head, amygdala and temporal lobe on 3D pCASL; hippocampal AI differed from controls in TLE with and without MTS; combining MRI with CBF AIs at optimal cutoffs lateralized 96 %.
- Wang et al. 2018, Neuroimage Clin 19:824 (doi:10.1016/j.nicl.2018.06.008): simultaneous ASL/FDG-PET, SEEG-defined MTLE (n = 12); normalized hippocampal ASL 0.84 ipsilateral vs 0.97 contralateral (≈ 14 % difference); ASL hypoperfusion matched SEEG, ASL–PET AI correlation r = 0.74.
- Rentzeperis et al. 2023, Epilepsy Res 193:107163: ipsilateral temporal hypoperfusion in both MRI+ and MRI− TLE, but asymmetry significantly increased only in MRI+; "lack of asymmetry in the MRI− group may negatively impact the utility of interictal ASL for lateralization".
- Tortora et al. 2022, Diagnostics 12:811 (doi:10.3390/diagnostics12040811): pediatric focal epilepsy (n = 65); SOZ detection 27 % visual, 73 % voxel z-score AI, 77 % voxel z-score vs age-matched normative CBF in MRI+; 18/46/64 % in MRI−; threshold z ≤ −1.64 on smoothed, normalized maps.
- Lam et al. 2020, J Neurosurg Pediatr 27:243 (doi:10.3171/2020.7.PEDS20397): quantitative z-score clusters raised sensitivity to 100 % but specificity fell to 23 %; visual reading 91 %/50 %.
- Sone et al. 2019, Front Neurol 10:318 (doi:10.3389/fneur.2019.00318): VOI-level ASL vs FDG-PET in 27 TLE; ASL discriminative value highest in temporal neocortex and amygdala VOIs; ASL not yet comparable to PET.
- Abdennadher et al. 2026, J Neuroradiol 53:101548 (doi:10.1016/j.neurad.2026.101548): multi-PLD ASL shows interictal hypo- and hyperperfusion extending beyond the focus; single-PLD accuracy depends on regional arterial transit time.
- Han et al. 2026 (CNS Neurosci Ther 32:e70876) and Aslam et al. 2022 (J Neurosurg 138:828): the PET Z-map/PASCOM designs the clinical tier was borrowed from use smoothed PET with far lower voxel noise; the z = 4 operating point does not transfer to unsmoothed ASL.

Common pattern of the methods that work: regional or smoothed quantities, relative (globally normalized) CBF, same-scanner controls, mesial-temporal ROIs, and lesional cohorts.

## 5. Enhanced estimators (v2) on both datasets

> Numbers in this section are as obtained on 2026-10-20 with the first external ASL-to-T1 matrices. Current values: Section 15 (re-estimated step 1) and Section 19 (z-first regional index, now the principal regional statistic).

Code: `scripts/v2/prep_subject_features.py` (ROI means with the subject's own parcellation or the fixed atlas; 8-mm-smoothed CBF on a mirror-symmetric 2.4-mm grid) and `scripts/v2/analyze_v2.py` (regional normative LI z per ROI; smoothed voxel-wise normative AI with hypoperfused-mass lateralization; every threshold calibrated on leave-one-out controls at a 5 % false-positive call rate). Outputs: `ez_analysis_mdt/v2/<dataset>/`.

**Noise budget at the regional level.** Control SD of LI per ROI is 4–5 % (hippocampus 4.4–5.0 % in-house, 4.7 % Chalfont; median over 37 ROIs 3.9–5.5 %), i.e. ≈ 8–11 % in AI units, ten times smaller than the voxel-wise SD of Section 3.1. A 10–20 % asymmetry is a 1–2.5 SD event at the regional level and invisible at the voxel level.

**In-house (13 unilateral, 8 L / 5 R, HCP controls):** sign rules agree in 7–9 of 13 (balanced accuracy 0.55–0.68; always-left 0.62); only 1–3 patients exceed the control 95th percentile. Smoothed voxel calibration: LOO controls 4.1 % of GM beyond |z| ≥ 1.96 (nominal 5 %), patients 2–35 %. Nothing is distinguishable from chance at this n (95 % interval ≈ ± 0.27).

**Chalfont (93 unilateral, 43 L / 50 R, 66 same-scanner controls):**

| Estimator | Sign rule | Balanced acc. (Wilson 95 %) | Calibrated calls (control FP 6 %) |
|---|---|---|---|
| Regional temporal z | 61/93 | 0.65 (0.56–0.75) | 13 called, 12 correct |
| Regional all-37 z | 60/93 | 0.64 (0.54–0.74) | 14 called, 13 correct |
| Regional mesial z | 60/93 | 0.64 (0.54–0.74) | 12 called, 7 correct |
| Smoothed voxel, 37-ROI scope, t = 2 | 59/93 | 0.63 (0.53–0.73) | 8 called, 8 correct |
| Smoothed voxel, temporal scope | 53/93 | 0.56 | threshold at the ±1 boundary: not a 5 % calibration (control FP 14 %) |

Majority baseline 0.54. The regional temporal sign rule beats the majority baseline (binomial p ≈ 0.02) and a calibrated call is correct in 12 of 13 patients. Calibration of the smoothed voxel model on Chalfont: LOO controls 3.8 % of GM beyond |z| ≥ 1.96, patients 7.0 %.

**Strata (sign rules, Chalfont).** Temporal lobe epilepsy 34/49 (0.70, temporal statistic); lesional TLE 25/34 (0.74, mesial statistic); resection-defined side 9/12 (0.75); frontal 12/21 (0.53, chance); MRI-negative 32/47 (0.65 temporal). Calibrated temporal calls: 13 patients, 12 correct (6 lesional, 6 MRI-negative); the miss is D019, a left FCD with left *hyper*perfusion (z = +4.8), i.e. the one case where a direction-aware rule on relative CBF would have been right. Offset-free direction (GM-normalized ROI CBF) splits the cohort 47 hyper / 46 hypo, and the deviating side equals the reference in 57 %, so direction remains unhelpful for lateralization even without the global offset.

**Reading.** The large same-scanner dataset shows a modest, reproducible lateralizing signal (≈ 0.65 balanced accuracy, ≈ 92 % precision when a calibrated call is made) that the 13-patient in-house sample cannot resolve. The failure in the paper is therefore both: the voxel-wise method as implemented has no sensitivity to realistic effect sizes and no calibration, and the in-house sample is too small to measure a 0.65-vs-0.54 difference. See Section 7 for the as-implemented method on Chalfont.

## 5b. Multi-metric view (clinician's lens)

`scripts/v2/multimetric_comparison.py` → `ez_analysis_mdt/v2/<dataset>/multimetric_comparison.csv`. For every method: call rate, PPV of calls, sensitivity per side (no-call = miss), balanced accuracy, AUC with bootstrap CI, LR+, κ, control FP rate, strata. No single metric ranks methods; the call-rate × PPV Pareto front is reported.

Chalfont Pareto front: regional temporal z̄ always calling (call 1.00, PPV 0.66, AUC 0.69, LR+ 1.9, MRI-negative 32/47) → voxel rule strong+moderate (0.71, 0.68) → voxel rule strong only (0.22, 0.80, LR+ 4) → regional all-37 calibrated (0.16, 0.87, LR+ 6.5) → regional temporal calibrated (0.14, 0.92, LR+ 12, κ 0.85) → smoothed voxel calibrated (0.09, 1.00).

What one metric hides: "always majority side" reaches raw agreement 0.54 with sensitivity 1.00/0.00; the mesial statistic matches the temporal one on balanced accuracy (0.64 vs 0.65) but has the lowest AUC (0.63) and the worst calibrated calls (7/12, PPV 0.58), so it is dominated at every operating point; the voxel rule's moderate calls add coverage (0.71) without precision (0.68) and a worse right-sided sensitivity (0.42). In-house (n = 13) every always-calling method gives 7–9/13 and calibrated calls are 0–2, so the in-house cohort cannot rank methods at all.

**Recommendation.** Report the regional temporal statistic at two operating points: the continuous value with the control range (coverage) and the calibrated call (precision), never the mesial-only statistic alone, and always with the control FP rate and per-side sensitivity.

## 6. Independent code review (fresh agent, read-only; items marked ✔ were re-verified in the code by me)

Critical / major:
1. ✔ Direction inference runs on absolute CBF against HCP controls; whole-brain offset vs. fraction of hyper clusters has Spearman ρ = 0.87 (p = 5e-6) across the 17 patients; 72 % of clinical-tier pair members are "subtle", and for those the predicted side is simply the side farther from the HCP mean, i.e. the global offset. Same conclusion as Section 3.2.
2. ✔ Cluster definition mismatch (Section 3.2b).
3. ✔ No null for cluster inference; zAI tails are far heavier than Gaussian (Bonferroni-level |z| ≳ 5.3 retains 3.1 % of voxels in every patient, nominal 1e-7); one native voxel becomes ~30 grid voxels after spline resampling, so the 50-voxel extent is satisfied by a single extreme native voxel. Peak zAI is clipped at 20 in 16/17 patients, at brain-edge, susceptibility and partial-volume sites.
4. ✔ Rule selection is post hoc over 40 configurations; exact hypergeometric p for the best rule (9/13 with 10 L predictions) is 0.31, for the production rule 0.68. No CI on balanced accuracy.
5. ✔ The GM / 37-ROI mask is not mirror-symmetric (`valid = brain_mask & gm_mask & patient_valid & sd_ai > 0`), so mirrored clusters differ in size by a median 5–7 %, 2–20 pairs per patient disagree on the predicted side between their members, 15–25 % have no clean mirror, and summed left volume exceeds right by 1–3 % in 12/17 patients, a bias toward the 8:5 left majority. Fix: `gm &= np.flip(gm, 0)` once, and evaluate per-side z on the union of mask and flip(mask).
6. ✔ `03_clinical_maps.py` README/FSLeyes labels describe the superseded polarity-flip convention ("left-dominant usually points away from the EZ"); the step-06 report uses the opposite convention.
7. "Moderate" confidence is reachable with a single 51 mm³ temporal cluster on one side; with 55–190 clinical-tier clusters per patient this happens by chance. The literature attributions for the thresholds (Bartolomei 2008; Boscolo Galazzo 2016; Aslam 2022) do not support a 51 mm³ extent at ASL resolution.

Minor:
8. ✔ Mirror max-pooling of the AI SD is a no-op: AI is exactly antisymmetric and the validity mask is symmetric, so SD(v) = SD(mirror v) identically. The 2026-05-20 fix acted through the 5 % floor only; comment and manuscript Methods should be corrected.
9. The 5 % floor makes z non-comparable across regions (it penalizes low-variance deep GM relative to convexity cortex, which is where clusters land); clipping at ±20 destroys ordering among the extreme population, so ranking by peak is arbitrary.
10. Validity `(L > 0) & (R > 0)` selects on noise sign and admits pairs such as (0.5, 15) with |AI| ≈ 190, the clipped population.
11. Pipeline A: orientation chosen in-sample and the bootstrap CI does not re-select it; the 0/13 LOOCV of two scores is the anti-learning artefact of a null signal; `cohen_d_directional` standardizes by between-ROI variance (not an asymmetry effect size); `build_comprehensive_asymmetry.py` includes zero-perfusion voxels in regional means and uses original-space data with the patient's own parcellation.
12. Clusters are labelled with the control consensus parcellation while step 03 masks with the patient's own parcellation (P024's cavity is labelled "R-temporal" by control anatomy).

## 7. As-implemented method on Chalfont (pre-specified primary endpoint)

All stages completed 2026-10-20 13:00 (`external_chalfont/results_zscore/lateralization/eval_*.csv`).

> As obtained on 2026-10-20. After the step-1 re-estimation (Section 15) the primary rule is 49/93 (balanced accuracy 0.53) with a strong or moderate call in 44/66 (67 %) of the leave-one-out controls.

| Quantity | Value |
|---|---|
| Calibration, GM % with \|zAI\| ≥ 1.96 | LOO controls 6.1 % (median 4.5 %); patients 9.6 % (median 7.5 %) |
| Primary rule, clinical tier, 93 unilateral (43 L / 50 R) | 58/93 agree (62 %), balanced accuracy 0.63, majority 0.54, binomial p = 0.06 |
| Calls | 48 L, 40 R, 5 bilateral; strong 16/20, moderate 29/46, weak 13/22 |
| Strata | lesional 32/46 (0.69); MRI-negative 26/47 (0.55); temporal 33/49 (0.67); frontal 10/21 (0.47); resected 8/12 (0.67) |
| Control false-positive call rate (LOO, clinical tier) | any call 63/66 (95 %); strong or moderate 37/66 (56 %, CI 44–67 %); strong 6/66 (9 %); specificity of strong/moderate 0.44 |
| Secondary endpoint 1 (in-house best rule, direction-aware majority) | 50/93 (0.54): did not replicate |
| Volume index AUC | 0.55 (0.42–0.67) |

**Reading.** On same-scanner data with n = 93 the as-implemented rule shows a weak signal (0.63) and the enhanced regional statistic a slightly stronger one (0.65) with far better precision when calibrated (12/13 vs strong calls 16/20). The in-house negative result was therefore mostly the sample and the off-site controls; the method's defects (Sections 3.1–3.3) cap what any voxel-wise cluster rule can deliver and explain why its calls cannot be trusted individually.

## 8. Recommended redesign, in order of expected gain

1. **Change the unit of inference from the 0.8-mm voxel to regions (and, for maps, to ≥ 8–10 mm smoothed, 2-mm data).** Compute AI/LI on ROI mean CBF (hippocampus, amygdala, parahippocampal, entorhinal, temporal pole, fusiform, inferior/middle/superior temporal, insula) and on heavily smoothed maps; z-score against controls; report per-ROI z with the control false-positive rate.
2. **Normalize globally before any absolute comparison.** Divide CBF by the subject's GM mean (or use the AI alone, which is global-free) and drop the absolute per-side z direction rule; infer direction from the normalized ROI CBF of each side.
3. **Calibrate every threshold on controls run as pseudo-patients (leave-one-out).** Choose the operating point by the control false-positive rate (e.g. ≤ 5 % of controls receive a lateralizing call), not by PET literature values.
3b. **Define clusters at the tier threshold** (voxel threshold = tier, extent in native voxels after smoothing), symmetrize the analysis mask, label with the patient's own anatomy, and make the map (step 03) and the report (step 06) use one definition.
4. **Replace cluster counting with a single calibrated statistic per hemisphere** (e.g. mean z over mesial-temporal ROIs, or smoothed-map cluster mass with a permutation/empirical-null extent threshold). Count each mirrored pair once by construction (use the positive-AI member only).
5. **Use same-scanner controls** (the Chalfont design) and age-matched bands without gaps; if HCP controls are kept, harmonize (ComBat-style) or restrict to the AI.
6. **Acquisition and QC:** record time since last seizure and medication; use the multi-PLD ATT map to flag vascular/transit artifacts that masquerade as asymmetry; analyze P024 separately.
7. **Clinical output:** a one-page report with (a) per-ROI z table with control reference ranges, (b) one smoothed asymmetry map at the calibrated threshold, (c) the subject's global CBF and calibration (fraction of GM beyond the control 95 % range), and (d) an explicit "no lateralizing abnormality" call when nothing passes the calibrated threshold.
8. **Validate on the pre-specified Chalfont endpoint** before any claim; report balanced accuracy with the majority baseline and the control false-positive rate every time.

## 8b. Independent code review of v2 (2026-10-20, second pass)

Fixed after review: rounded threshold in `multimetric_comparison.py` (all-37 calibrated calls 15/13 → 14/13, PPV 0.93); LR+ now averaged over sides (a constant call gives 1.0); Pareto flag and composite rank on unrounded values with NaN kept out; exact-zero statistic = no call; V variants whose LOO 95th percentile sits at |LI_M| = 1 are flagged `threshold_at_boundary` (only V_all_t2 is a true 5 % calibration); in-house stratum renamed 'invasively supported'. Headline numbers unchanged.

## 9. Advanced-method spike (2026-10-20)

`scripts/v2/advanced_lateralization.py`: covariate-adjusted regional normative model (age, sex, global GM CBF), antisymmetric L2 logistic regression over 37 LI z and 37 per-side relative-CBF z with mirror augmentation and no intercept (nested LOO), zero-shot transfer to the in-house scanner, and lobe-level localization. Result: 55–59/93 (balanced accuracy 0.59–0.63) versus 60/93 for the untrained temporal mean z; calibrated calls degenerate (control score range wider than patients); transfer 3–6/13; lobe localization 25 % vs 68 % majority. Conclusion: the statistical model is not the bottleneck; ASL signal, reference-standard quality and modality are. Full reasoning and the recommended path: `docs/superpowers/specs/2026-10-20-advanced-lateralization-design.md` (private).


## 10. Protocol compliance, analysis 3 on its own, and lobe-level localization (2026-11-03)

The study's analysis plan (Winston's protocol note) lists four analyses on one registration chain (ASL → T1 → symmetric
template): (1) region LI on the FreeSurfer parcellation, (2) voxel-wise AI in symmetric space, (3) voxel-wise z of CBF
against controls, (4) z of the voxel-wise AI. Status: all four exist. Deviations: Chalfont has no FreeSurfer parcellation
(fixed template atlas); the symmetric template is study specific, not a published symmetric MNI atlas. Analysis 3 had
only fed the direction class until `scripts/audit/perfusion_z_lateralization.py --dataset inhouse|chalfont`
(→ `ez_analysis_mdt/perfz/<dataset>/{summary,localization,localization_per_patient,localization_lobe_fraction}.csv`).

| Rule (analysis 3, 37-ROI gray matter) | Chalfont (93 unilateral; 66 LOO controls) | In-house (13; HCP controls) |
|---|---|---|
| side with more hypoperfused voxels (z ≤ −2) | 59/93, bal. 0.63, AUC 0.64 (0.53–0.76), binomial p = 0.04 | 6/13 (0.45) |
| same, temporal lobe only | 58/93 (0.62) | 8/13 |
| sign of mean-z difference, temporal | 58/93 (0.62) | 10/13 (0.78; Wilson 0.50–0.92, in-sample) |
| calibrated call (95th pct of \|d\| in LOO controls; 6 % FP) | 13 called, 11 correct (LR+ 5.1, κ 0.70) | 4 called, 3 correct |
| offset-corrected (z − median GM z), hypo volume | 54/93 (0.58) | 6/13 |
| reference: analysis 4 primary rule / regional z̄_temporal / majority | 58/93 / 61/93 (calibrated 12/13) / 50/93 | 7/13 / 8/13 / 8/13 |

Lobe-level localization (patients with one clinical lobe; lobe with the most abnormal voxels on the clinical side):

| Method | Chalfont (72: 49 temporal, 21 frontal, 1 parietal, 1 occipital) | In-house (13) |
|---|---|---|
| analysis 4, \|zAI\| ≥ 1.96 | 28/72 (frontal named in 57; temporal patients 9/49, frontal patients 19/21) | 2/13 (P024, P029) |
| analysis 3, z ≤ −2 (raw / offset-corrected) | 35/72 / 34/72 (frontal named in 45) | 1/13 |
| regional z̄, most negative lobe on the predicted side | 18/72 | — |
| counts divided by lobe size (analysis 3) | 23/72 | 2/13 |
| always "temporal" | 49/72 | 12/13 |

Reading: analysis 3 lateralizes like analysis 4 and below the regional statistic; in-house it is confounded by the global
offset (P027, P023: largest negative offsets, > 29 k hypoperfused voxels per hemisphere, wrong side). No map localizes:
antisymmetry (a cluster carries no side), boundary/noise voxels collected by the largest lobe, and the offset in analysis 3.
Localize only after a calibrated side call, at the regional scale, with per-region control false-positive rates.

Manuscript (2026-11-03): analysis-plan paragraph, `sec:perfz`, `sec:perfz_results`, rows in `tab:enhanced`,
`tab:method_comparison`, `tab:reading`, Algorithm 6, file-table row. Cluster-pair counts in the Results were relabelled:
698/562/2/3883 (median 313 per patient, 128–399) are the counts of all 1.96 clusters, not of the research tier
(688/442/2/3421; median 275, 90–373); the per-patient volumes in the table are 1.96-cluster volumes.

## 11. Thesis compliance, and why sensitivity and specificity cannot both be reasonable (2026-11-03)

**Did we follow the thesis (Rai 2026, `manuscript/Thesis.pdf`, Methods pp. 55–58)?** The thesis specifies (a) a ROI
analysis: AI = 100 (L − R)/(L + R) of mean CBF in 36 FreeSurfer regions (ASL registered to T1, 0.8 mm), |AI| ≥ 10 read as
significant (threshold taken from Hauf 2009 / Lim 2008), compared with the MDT lateralization; and (b) a voxel-wise
analysis: z = (patient CBF − control mean)/control SD against 60 age-matched HCP controls (3 sex-pooled bands built from
12 age × sex strata of 15), |z| ≥ 1.96 with an extent threshold K_E = 100 voxels, clusters read visually on the T1 with the
aparc+aseg overlay. The thesis reports reader-judged usefulness (voxel-wise "useful" in 7/13 unilateral patients, 6 hypo-
and 1 hyperperfused) and no sensitivity or specificity of its own; its discussion asks for subject-specific thresholds
and notes outliers in hyperperfused clusters and z-scores "beyond physiologically plausible ranges".

| Thesis step | Our implementation | Followed? |
|---|---|---|
| ROI AI, 36 regions, |AI| ≥ 10 | same AI on 37 pairs (thesis 36 + thalamus); the fixed |AI| ≥ 10 rule was never scored until today (`scripts/audit/thesis_roi_rule.py`); Pipeline A used ROC-fitted aggregations instead | partly |
| voxel z of CBF vs controls, |z| ≥ 1.96, K_E 100, visual reading | computed in step 01 (analysis 3) but used only for the direction class until 2026-11-03; our primary voxel analysis is the asymmetry z (analysis 4, Winston note) | partly (deviation justified by the note) |
| controls: 3 bands × 60, sex-pooled | same bands (`FM_20_39/40_59/60_79`) | yes |
| MNI space, 0.8 mm upsampling | MNI 0.8 mm plus flip-symmetric template registration (calibration 31 % → 13 %) | deviation, justified |
| reader judgement of usefulness | replaced by explicit rules, balanced accuracy, control false-positive rates | deviation, intended |

**The thesis ROI rule scored explicitly** (side with more hypoperfused regions at |AI| ≥ 10; `ez_analysis_mdt/audit/thesis_roi_rule/`):

| Scope | Chalfont (93 pat., 66 ctl) | In-house (13 pat., 180 HCP ctl) |
|---|---|---|
| temporal (10 pairs) | called 36/93, correct 26 (side acc. 0.72), balanced 0.28; **35 % of controls have a flagged temporal region** | called 9/13, correct 5 (0.56); **73 % of controls flagged** |
| all 37 pairs | called 64/93, correct 39 (0.61), balanced 0.42; 59 % of controls flagged | called 12/13, correct 7 (0.58); 91 % of controls flagged |

A 10 % asymmetry is about one control SD of a regional LI (SD 0.045–0.05 → AI SD ≈ 9–10 %), so with 10 temporal regions
most healthy subjects exceed it somewhere; the threshold is a PET/SPECT convention that does not transfer to ASL region means.

**Sensitivity and specificity over the whole threshold range** (`scripts/audit/sens_spec_operating_points.py` →
`ez_analysis_mdt/audit/sens_spec/`; sensitivity = patients called on the correct side, specificity = leave-one-out
controls not called, detection AUC = |statistic| of patients vs controls):

| Statistic | Chalfont detection AUC (95 % CI) | always call: sens / side acc. | at spec 0.80: sens (side acc.) | at spec 0.90: sens (side acc.) | In-house detection AUC |
|---|---|---|---|---|---|
| regional temporal z̄ | 0.53 (0.44–0.62) | 0.66 / 0.66 | 0.20 (0.73) | 0.17 (0.80) | 0.53 |
| regional all-37 z̄ | 0.55 (0.45–0.64) | 0.65 / 0.65 | 0.25 (0.82) | 0.17 (0.89) | 0.60 |
| regional mesial z̄ | 0.48 (0.39–0.56) | 0.65 / 0.65 | 0.16 (0.65) | 0.09 (0.57) | 0.49 |
| smoothed z-mass LI (all GM) | 0.45 (0.36–0.54) | 0.63 / 0.63 | 0.19 (0.90) | 0.11 (1.00) | 0.51 |
| smoothed z-mass LI (temporal) | 0.50 (0.41–0.59) | 0.57 / 0.57 | 0.16 (0.68) | 0.00 | 0.60 |
| analysis 3, temporal mean-z difference | 0.51 (0.42–0.60) | 0.62 / 0.62 | 0.19 (0.78) | 0.16 (0.83) | 0.62 |
| analysis 3, hypoperfused-volume LI | 0.45 (0.36–0.54) | 0.63 / 0.63 | 0.16 (0.94) | 0.11 (1.00) | 0.49 |

**Reading.** No statistic has an operating point with sensitivity and specificity both above 0.5. The reason is not the
rule but the signal: the *magnitude* of interictal asymmetry in patients is indistinguishable from the healthy range
(detection AUC ≈ 0.5 in 93 patients with same-scanner controls), while the *sign* carries only a weak side signal
(66 % correct, balanced accuracy 0.65). Every threshold therefore trades one error for the other: always calling gives
sensitivity ≈ 0.65 at specificity 0; a 5 % false-positive threshold gives specificity 0.94 at sensitivity 0.13–0.17 (the
"12 of 13 calibrated calls" of the manuscript). Methods tuning cannot manufacture a magnitude signal that is absent at
this noise level (regional LI SD ≈ 0.05; interictal TLE hypoperfusion 10–20 %, i.e. 1–2 SD at best, 0.5–1 SD in most
patients), against a clinical-hypothesis reference. The best available lateralizer remains the regional normative z̄
(temporal or all-37) read by sign, with the calibrated call as a high-precision, low-coverage adjunct; the thesis rule
and the voxel-wise cluster rules are dominated at every operating point.

**What would raise both numbers** (evidence-based, not yet done): acquire closer to seizures or postictally
(Gaxiola-Valdez 2017: postictal hypoperfusion localizes the SOZ), partial-volume and transit-time (multi-PLD ATT) corrected
GM CBF, more averages or background suppression for SNR, outcome-defined (resection + Engel I) reference sides, and
combination with structural asymmetry (hippocampal volume/FLAIR) or FDG-PET where available; see Section 12 for the
2023–2026 literature comparison.

## 12. What the 2023–2026 literature does differently (2026-11-03)

Full survey with 70 PubMed-verified records (PMID + DOI), per-component comparison and a ranked list of strategies:
`docs/audit/LITERATURE_ASYMMETRY_METHODS_2023_2026.md`. Headlines:

- **No 2023–2026 ASL study reports both sensitivity and specificity for single-subject lateralization with a control
  false-positive check.** The only ASL voxel-AI study (Mattioli 2026, children, n = 28) uses no controls and no numeric
  threshold; its 92.9 % "concordance" is a reader's call, not a tested rule. Interictal perfusion gives a confident
  lateralization rarely wherever it is measured (interictal SPECT 4.5 % high-confidence calls, Baradaran-Salimi 2024;
  PET surface z-map temporal sensitivity 0.41 at specificity 0.96 against SEEG, Han 2026), so our 14 % calibrated call
  rate at 6 % FP is in line with the field.
- **The methods that do reach sensitivity ≈ 0.87 / specificity ≈ 0.91** (Zhang 2025, PET, MRI-negative, resection +
  outcome reference) share features we do not use: cortical-surface sampling at 50 % depth, 20-mm FWHM surface
  smoothing, global-mean normalisation, same-scanner controls and a rank threshold (lowest 0.5 % of vertices) instead
  of a fixed |z|. They are PET, not ASL.
- **Structural asymmetry outperforms perfusion asymmetry by a wide margin:** hippocampal volume AI alone lateralizes
  histological hippocampal sclerosis with AUC 0.95–0.96 at fixed cut-offs (Ndagijimana 2026, n = 442); asymmetry
  features z-scored against controls with a logistic model reach 90 % sensitivity / 94 % specificity with external
  validation (AID-HS, Ripart 2025). Our `aparc+aseg` files are in MNI space (227 × 272 × 227, 0.8 mm) for patients and
  controls alike, so a native-space volume AI still needs the FreeSurfer `aseg.stats`; not done today.
- **Global-level normalisation before any one-sided comparison** is standard (Rentzeperis 2023 GM-median; Han/Zhang
  global mean) and Abdennadher 2026 states that asymmetry indices cannot separate a global shift from a focal one —
  the mechanism behind our direction-class artefact (ρ = 0.87). Our offset-corrected analysis-3 variant is the additive
  version and gave no lateralization gain (54/93).
- **Harmonised or held-out controls** (Jin 2023: FCD detection 50 % → 71 % after resolution/global harmonisation and age
  pruning; Qian 2026: 0 FP in 10 held-out controls) and **per-side ROC cut-offs** (Kershaw 2025: left sens 0.90 / spec
  0.80, right 0.88 / 0.76 for a PET z-score asymmetry index) are the two transferable steps; both tested in
  `scripts/audit/strategies_2023_2026.py` (results in Section 13).
- **Not evidence of a better ASL method:** ML lateralization accuracies of 0.90–1.00 come from structural/diffusion
  features in lesional TLE with small or split-sample validation; the Chen 2026 meta-analysis grades them at very high
  risk of bias. MAP z-maps in truly MRI-negative patients reach balanced accuracy 51–60 % with 3–6× more false than
  true positives (Fearns 2023) — the same profile as our voxel-wise maps.

## 13. Search for an operating point with both sensitivity and specificity reasonable (2026-11-03)

`scripts/audit/best_operating_points.py` → `ez_analysis_mdt/audit/best_operating_points/summary.csv`. For every candidate the
best balanced operating point max_t min(sensitivity, specificity) is reported (sensitivity = patients called on the correct
side, specificity = leave-one-out controls not called), with the detection AUC as the ceiling.

| Candidate | Chalfont (93 / 66): best min(sens, spec) | In-house (13 / 180): best min(sens, spec) |
|---|---|---|
| regional temporal z̄ (single statistic) | 0.40 (sens 0.40, spec 0.41; detection AUC 0.53) | 0.45 (AUC 0.53) |
| combined mean of 3 control-standardized statistics (regional z̄, smoothed z-mass, analysis-3 temporal difference) | 0.43 (AUC 0.50) | 0.48 (AUC 0.61) |
| consensus of 3/3 signs + magnitude gate | 0.42 (85 % of controls also agree in sign) | 0.46 |
| per-side Youden cut-offs, peak-cluster rule (§12) | collapse to always calling / 92 % control FP | — |
| hippocampal volume AI (Chalfont: native FSL FIRST; in-house: MNI-space aparc+aseg) | 0.52 (sens 0.52, spec 0.53; detection AUC 0.70); sign 62/93, HS 16/18 | 0.39 (AUC 0.53); fixed cut-offs ±0.07: 1 called |
| amygdalar volume AI (Chalfont: native FSL FIRST; in-house: MNI-space aparc+aseg) | 0.41 (AUC 0.52); sign 61/93 | 0.54 (AUC 0.74, n = 13; fixed cut-offs: 8 called, 4 correct, control FP 0.37) |
| two-feature antisymmetric logistic (regional z̄ + hippocampal AI), leave-one-out | 0.51 (AUC 0.67); sign 64/93 | 0.23 |

**Verdict.** No method on these data reaches sensitivity and specificity both ≥ 0.6; the best balanced point of any
perfusion statistic is 0.40–0.48, which is what a detection AUC of 0.50–0.55 allows. The requirement cannot be met by
changing rules, thresholds, combinations or priors derived from the existing images. It can only be met by changing the
signal or the reference: (1) peri-ictal or postictal acquisition (Gaxiola-Valdez 2017), (2) partial-volume and transit-time
corrected gray-matter CBF with more averages, (3) native-space hippocampal/amygdalar volumes (FreeSurfer `aseg.stats` or
HippUnfold/AID-HS) as a structural prior — tested on Chalfont with FSL FIRST below: detection AUC 0.70 but best balanced point
0.52, so even the structural prior does not meet the requirement, (4) outcome-defined reference sides, and (5) surface-based z-maps with 20-mm smoothing for the
in-house cohort, where HCP-ASL surface CBF exists. These are acquisition and segmentation steps, not analysis steps; only (3)
could be run on today's data (Chalfont), and it did not reach the requirement either.

**Structural prior, native space (run 2026-11-03 18:41–19:22, 170/170 segmentations, 0 failures).** The Chalfont staged T1
(`external_chalfont/staged/<ID>/T1_brain.nii.gz`, 1 mm MPRAGE, native) was segmented with FSL FIRST (hippocampus and amygdala,
`scripts/audit/first_volume_ai.sh`, 84 s per subject, 8 in parallel under `run_capped.sh`) and scored by
`scripts/audit/volume_ai_chalfont.py` → `ez_analysis_mdt/audit/first_chalfont/{volume_ai,results}.csv` (93 unilateral patients,
66 same-scanner controls; control hippocampal AI median −0.004, SD 0.052, 95th percentile |AI| 0.087).

| Rule (Chalfont, n = 93) | Called | Correct | Side accuracy among called | Control FP | HS 18 | Other lesion 9 | MRI-neg 42 | Detection AUC |
|---|---|---|---|---|---|---|---|---|
| hippocampal volume AI, sign | 93 | 62 (0.67, CI 0.57–0.75; bal. 0.675) | 0.67 | — | 16/18 | 3/9 | 24/42 | 0.70 (0.62–0.78) |
| hippocampal AI, calibrated 5 % FP (\|AI\| ≥ 0.087) | 31 | 24 | 0.77 | 0.06 | 11/13 | 2/4 | 1/4 | — |
| hippocampal AI, Ndagijimana 2026 cut-offs (−0.071 / +0.061) | 41 | 32 | 0.78 | 0.14 | 13/15 | 2/4 | 4/9 | — |
| amygdalar volume AI, sign | 93 | 61 (0.66) | 0.66 | — | 13/18 | 3/9 | 29/42 | 0.52 (0.43–0.61) |
| sequential: volume call, else regional z̄ calibrated call | 37 | 30 | 0.81 | 0.12 | 11/13 | 2/4 | 6/9 | — |
| sequential, then sign of regional z̄ (always calls) | 93 | 64 (0.69) | 0.69 | — | 14/18 | 4/9 | 28/42 | — |
| two-feature logistic (volume AI + regional z̄), LOO, sign | 93 | 64 (0.69, CI 0.59–0.77; bal. 0.686) | 0.69 | — | 16/18 | 1/9 | 29/42 | 0.67 (0.59–0.75) |
| two-feature logistic, calibrated 5 % FP | 27 | 22 | 0.81 | 0.06 | 9/11 | 1/2 | 3/5 | — |
| reference: regional temporal z̄, sign | 93 | 61 (0.66) | 0.66 | — | 11/18 | 5/9 | 29/42 | 0.53 (0.44–0.62) |
| reference: regional temporal z̄, calibrated | 13 | 12 | 0.92 | 0.06 | 3/3 | 0/1 | 6/6 | — |

Reading: the native-space hippocampal volume AI is the first feature on Chalfont with a detection AUC clearly above chance
(0.70), and it lateralizes hippocampal sclerosis as the literature says (16/18 by sign, 11/13 calibrated, 13/15 with the
published cut-offs). Outside HS it is at the perfusion level (MRI-negative 24/42 by sign, 1/4 calibrated). Adding perfusion
(sequential or two-feature logistic) raises the sign count from 62 to 64/93 and leaves the HS stratum unchanged, i.e. the
perfusion statistic contributes nothing the volume does not already carry. The best balanced operating point of the volume AI
is max_t min(sens, spec) = 0.52 (t = 0.028) and of the two-feature model 0.51, so the requirement "sensitivity and
specificity both ≥ 0.6" is still not met: the structural prior adds specificity (0.94 at 31 calls, PPV 0.77) but not
sensitivity, because 42/93 patients are MRI-negative and 21/93 are extratemporal. The in-house cohort cannot be tested this
way: every in-house anatomical file (`T1w_acpc_dc_restore`, `aparc+aseg`, including the controls' `T1w/` copies) is already on
the 227 × 272 × 227 MNI 0.8-mm grid, so its volumes are normalized; the MNI-space result above (hippocampal AI AUC 0.53,
amygdalar 0.74, n = 13) is the best available in-house. Native FreeSurfer `aseg.stats` for the in-house subjects would be
needed (`scripts/audit/first_volume_ai_inhouse.sh` exists but must not be run on these MNI-space files).

## 14. Registration chain, index definition, plain Flow, label provenance and the improvement list (2026-11-04)

**Label provenance.** In-house: the side is the MDT clinical diagnosis in Table 11 of the Rai 2026 thesis
(`manuscript/Thesis.pdf`, pp. 60–65), transcribed by hand into `ez_ground_truth.py` (`EZ_GROUND_TRUTH[pid]["ez"]` ∈ {L, R, B, U}
with the evidence string and a High/Moderate grade); imaging ID ↔ thesis # by age + sex + lesion, P014 matches no row and is
discarded; `dataset_config.ground_truth()` keeps ez ∈ {L, R} → 13 (8 L / 5 R). Chalfont: `external_chalfont/metadata/build_subjects.py`
derives `ez_side` from the clinical sheets in a fixed priority order, first hit wins (counts among the 93 evaluated): explicit
*Lateralisation* column of the SEEG-agreement workbook 47; numeric laterality code of the MNI QC table (1 = R, 0 = L) 13; *Side*
column of the recruitment database 4; regular expression over free text (recruitment log → lesion text → MRI report → diagnosis →
EEG; `bilat|bitemporal|both` → B, left and right → B) 29. `reference_tier`: resected (surgery date or histology) 12, lesion_mdt
(MRI-visible lesion, not operated) 34, clinical_hypothesis (MRI-negative) 47; no Engel/ILAE outcome exists in any readable file.
Filters: imaging-complete 101 → −N023 (ASL QC) −N066 (no Flow staged) → 99 z-maps → 93 unilateral (43 L / 50 R) + 6 bilateral
kept in the maps but outside every accuracy count; controls 70 → −C032, C047, C051 (ASL QC), −C025 retest → 66. The per-patient
method is recorded in `ez_side_method`.

**Registration chain as run** (`scripts/chalfont/reg_chalfont_subject.sh`, 170 subjects): (0) staging: T1_brain = 1-mm MPRAGE ×
GIF brain mask (bet fallback), asl_ref = eASL/PD_N4, tcflow (primary) and flow (secondary) as float32 with negatives kept; (a)
`flirt -dof 6 -cost normmi -search ±30°` on the whole head → `<ID>_asl2t1_init.mat`, refined by `flirt -cost bbr` on the GIF
white matter → `<ID>_asl2t1.mat` (2026-11-18; before that `bet asl_ref -f 0.3` preceded the normmi fit but kept the whole
head, see docs/pipeline/08-interactive-viewer.md "Why step 1 is brain to brain"); (b) `flirt -dof 6` (full search) then
`flirt -dof 12 -init -nosearch` → affine; (c) `fnirt --aff --subsamp 8,4,2 --miter 5,5,3 --infwhm 8,4,2 --reffwhm 6,2,0
--warpres 10,10,10 --regmod bending_energy --intmod global_non_linear_with_bias` → `<ID>_warp.nii.gz` (same parameters as
`symreg/reg_subject.sh`); (d) `applywarp --premat asl2t1 --warp --interp spline --datatype float` in one resampling →
`sym_perf/<ID>_perf_sym` (TC-Flow) and `<ID>_perfflow_sym` (Flow) on the 227 × 272 × 227 0.8-mm grid, nothing clamped; (e)
`applywarp --interp nn` of the GIF parcellation (brain mask only); (f) the warped T1 on the exact flip-symmetric 2-mm grid for
QC. Template: `symreg/templates/T1_sym.nii.gz` = mean of 30 HCP control `T1w_restore_brain` (10 per band, each scaled to its
98th percentile) on the HCP-MNI 0.8-mm grid, then (avg + flip₀(avg))/2 (`symreg/build_sym_template.py`): flip-symmetric by
construction, study-specific, not MNI152-sym. Atlas: `external_chalfont/atlas/consensus_parcellation_sym.nii.gz` = voxel-wise
mode of the 180 HCP control aparc+aseg warped to T1_sym (`scripts/chalfont/build_template_atlas.py`): 112 labels, mean label
agreement 0.77 (91 % of labelled voxels ≥ 0.5), GM 1.37 M voxels (699 cm³), 37-ROI scope 1.29 M; it supplies the GM mask, the
scope, the ROI means and the ASL QC of every Chalfont subject. Registration QC (`external_chalfont/qc/registration_qc.csv`):
4 flagged (C032 low NCC, excluded; D036, D040, N015 kept as a sensitivity set), residual flip |AI| of the warped T1 in tissue
15 % (13–19 %), coverage L/R ratio 0.995 (0.81–1.00). Deviations from the protocol note: transit-corrected CBF as the primary
map instead of eASL_Flow; a study-specific symmetric template instead of symmetrical MNI; a fixed template atlas instead of
FreeSurfer on each T1 (GIF labels serve as a brain mask only). Enhancements worth testing (deck slide 8): a same-scanner
Chalfont symmetric template, GIF labels for individual ROI means, fnirt at `--warpres 6` for mesial structures, and computing
the index on a 2-mm grid matched to the 1.9 × 1.9 × 4 mm acquisition.

**Index definition.** AI = 200 (L − R)/(L + R) = 100 (L − R)/((L + R)/2) is the left–right difference as a percent of the pair
mean; LI = AI/200 ∈ [−1, 1]. The z-score (AI − μ)/σ is invariant to any constant factor: AI and LI give the identical z map,
clusters and rules (checked on both cohorts, max |Δz| 4·10⁻¹³ voxel-wise, 4·10⁻¹⁵ regional). Six definitions × two scales ×
two cohorts (`scripts/audit/ai_definitions.py` → `ez_analysis_mdt/audit/ai_definitions/summary.csv`), each z-scored against the
same-dataset controls with LOO calibration:

| Definition | Chalfont regional temporal (93): sign · calibrated | Chalfont voxel 8 mm, 37-ROI: sign · calibrated | In-house (13) | Detection AUC |
|---|---|---|---|---|
| (L − R)/(L + R) × 200 = AI (current) | 61 · 12/13 | 59 · 8/8 | 8 | 0.53 |
| ln(L/R) | 61 · 12/13 | 59 · 8/8 | 8 | 0.53 |
| L − R (ml/100 g/min) | 58 · 9/10 | 56 · 8/8 | 9 | 0.51 |
| (L − R)/GM mean | 61 · 11/12 | 57 · 6/6 | 9 | 0.53 |
| z_L − z_R (analysis 3 as an asymmetry) | 60 · 6/7 | 56 · 8/8 | 9 | 0.53 |
| z_L − z_R on CBF/GM mean | 59 · 11/12 | 56 · 6/6 | 8 | 0.52 |

Detection AUC 0.51–0.55 everywhere, in-house 7–9/13 everywhere. Verdict: keep the ratio (the manuscript already writes it as
LI with AI = 200 LI); the form of the index is not the limiting factor, the spatial scale and the reference population are.

**Plain Flow (the protocol's eASL_Flow).** Features in `v2_features/chalfont_flow/`, results in `ez_analysis_mdt/audit/flow_variant/`
(same `analyze_v2.py` run as the TC-Flow one): regional temporal sign 65/93 (0.69) vs 61/93 for TC-Flow, calibrated 14/16 vs
12/13 at 6 % control FP, all-37 65/93 (calibrated 9/10), smoothed voxel mass in the 37-ROI scope 62/93 (8/8); per side Flow
L 26/43, R 39/50. TC and Flow agree in sign in 81/93 (57 correct when they agree); mean(TC, Flow) 63/93. Within the CI, but
consistently ≥ TC on every statistic; transit correction amplifies voxels with long δ (`ACQUISITION_CHALFONT.md`), so plain
Flow deserves to be the primary map in a future pre-registration.

**Structural prior + Flow** (`scripts/audit/volume_ai_chalfont.py --v2-dir ez_analysis_mdt/audit/flow_variant --tag _flow` →
`ez_analysis_mdt/audit/first_chalfont/results_flow.csv`): sequential rule (volume-AI calibrated call, else the sign of the Flow
regional temporal z̄) = 68/93 (0.73, Wilson 0.63–0.81, balanced 0.727; HS 14/18, other lesion 5/9, MRI-negative 28/42), the best
always-call result on the external cohort; the calibrated-only sequential rule calls 39 with 32 correct (control FP 0.12); the
two-feature logistic stays at 64/93. Only the thresholds come from controls and the sign rule has no fitted parameter, so the
number is in-sample only through the choice among candidates; it still needs a held-out confirmation.

**"The model only predicts left".** It does not: in-house primary rule L 4/8, R 3/5 (predictions 6 L / 6 R / 1 B); Chalfont
production rule, clinical tier, L 29/43, R 29/50 (48 L / 40 R / 5 B); Chalfont regional temporal sign L 24/43, R 37/50.
"Always left" is the majority baseline the rules are compared with, not a rule. The near-chance balanced accuracy is
under-power (detection AUC ≈ 0.5), not one-class overfitting.

**Improvement list (deck slide "What could be improved, method by method"): implementation status.** Code landed today, results
pending from the running analysis: mirror-Dice flip-consistency QC with a pre-specified median − 3·MAD exclusion rule in
`scripts/chalfont/make_qc.py` (`mirror_dice_t1`, `mirror_dice_perf`, flag `low_mirror_dice`); GIF GM/WM probability maps warped
onto the v2 grid by `scripts/v2/prep_subject_features.py --tissue` and partial-volume-corrected CBF via `scripts/v2/analyze_v2.py
--pvc`; in `analyze_v2.py`: empirical t* (5 % control GM fraction) and Student-t null, cluster-level inference with extent counted
at the threshold and a LOO-control cluster-size null (≥ 1 native voxel), threshold families ranked by control coverage, nested
leave-one-out over patients, a global-offset column next to the direction class; `interactive_viewer.py --dataset chalfont`.
Not done and why: age-band templates (re-registration of 197 + 170 subjects), outcome-defined reference (no data), the 13-method
0.8-mm thresholding run on pseudo-controls (hours). **Results of the improvement list (run 2026-11-04 15:06–15:20; `ez_analysis_mdt/v2/{chalfont,inhouse}/` extended, `ez_analysis_mdt/audit/{flow_variant,pvc_variant,flow_pvc_variant}/`, `extensions.json`, `threshold_families.csv`, `C_*.csv`).**

| Fix | Implemented in | Effect on Chalfont (93 / 66 LOO controls) | Kept |
|---|---|---|---|
| mirror-Dice flip check + median − 3·MAD exclusion | `scripts/chalfont/make_qc.py` (`mirror_dice_t1`, `mirror_dice_perf`, flag `low_mirror_dice`) | median Dice 0.943 (0.887–0.966); 6 patients flagged (D026, D036, D040, D046, D062, N023); regional z̄ 65/93 → 62/89 (Flow), 61/93 → 58/89 (TC): same rate | yes, as QC |
| empirical / Student-t voxel null | `analyze_v2.py` (`t_star_5pct`, `t_cut_student_97.5`) | t* = 1.80–1.85 (Gaussian 1.96 flags 3–4 % of control GM at 8 mm), Student-t 2.00; ≤ 2 side calls change | yes, reported |
| cluster extent at the threshold, ≥ 1 native voxel, LOO-control cluster-size null | `analyze_v2.py` (`C_<scope>_t<t>_sign`, `_clusternull`) | temporal cluster-null call 20 called / 17 correct at 6 % FP (TC; Flow 15/13, PVC 15/14) vs 13/12 for the regional calibrated rule; sign 61/93, same as the regional statistic; null = 440 (temporal) / 1 768 (scope) voxels at 2.4 mm | yes |
| GM-normalised second z + offset reported with the class | `analyze_v2.py` (`global_offset_z`) | Spearman offset vs direction class −0.43 (TC), −0.54 (Flow), −0.34/−0.51 (PVC), −0.45 in-house: the artefact is reported, not removed | yes |
| threshold families ranked by control coverage | `analyze_v2.py` → `threshold_families.csv` | fixed 1.96 ≈ Student t ≈ t*: control coverage 3–4 %, coverage AUC 0.68–0.71, sign 58–63/93; FDR q 0.05 and Bonferroni: 0 % control coverage but 41–54 calls, precision 0.62–0.76, calibrated FP 0.12–0.20; two-means split: 30 % control coverage | yes; 13-method 0.8-mm run on pseudo-controls not done |
| nested leave-one-out over statistics | `analyze_v2.py` (`nested_LOO_best_statistic_sign`) | 61/93 TC (picks z̄_T in 93/93 folds), 58/93 Flow (z̄_T 86, z̄_37 7), 59–60/93 with PVC (picks z̄_37): selection optimism 0–7 patients | yes |
| partial-volume correction (GIF GM/WM on the v2 grid) | `prep_subject_features.py --tissue`, `analyze_v2.py --pvc` | regional z̄ 57/93 TC, 58/93 Flow (vs 61 and 65); calibrated 9/10 and 6/7; worse on every statistic | option, not default |
| age-band templates; outcome-defined reference | — | not done: 367 re-registrations; no outcome data | — |

In-house (13): cluster-level 6/13, nested LOO 6/13, t* 1.85; nothing changes the 7–9/13 band. Reading: of the improvement list only the cluster-size null changes an operating point (more calibrated calls at the same 6 % false-positive rate); every other fix is a reporting or QC improvement, and partial-volume correction lowers accuracy on these 4-mm-slice data.

## 15. Chalfont ASL -> T1 step re-estimated and the chain re-run (2026-11-18)

Re-run of the whole Chalfont chain on the new matrices (2026-11-18 evening, `run_chalfont_pipeline.sh both all` under run_capped 48G, then v2 features rebuilt from scratch -- `prep_subject_features.py` skips existing npz, so the stale `v2_features/chalfont*` had to be deleted first and the base pass run before `--tissue` -- analysis #3, FIRST prior, audits, misdetected report): pre-specified voxel rule 58/93 (0.62) -> **49/93 (0.53, below the 0.54 baseline)**, Strong/Moderate/Weak 18/21, 18/39, 13/28, LOO controls with a Strong/Moderate call 37/66 -> **44/66 (67 %)**; 19 of 93 calls flipped, most near-ties, median hemispheric cluster-volume asymmetry 0.68 -> 0.55 log units (part of the old asymmetry was registration). Flow-map rule 56/93 (0.60), controls 42/66. Regional z temporal sign 61 -> 60/93 (cal. 12/14), Flow 65 -> 64/93 (cal. 14/16), nested LOO 54/93 TC / 64/93 Flow; voxel mass 59 -> 57/93; #3 hypo-voxels 59 -> 55/93 (temporal sign 58/93 unchanged); FIRST volume AI unchanged 62/93, sequential 68 -> 67/93; best balanced point 0.41-0.52. Old-matrix headline tables are snapshotted only in the session scratchpad. Deck slide 13 carries the before/after table, and the manuscript (91 scripted replacements; Methods step (a) now describes the BBR refinement, Greve & Fischl 2009; 4,907 words, 39 pages) and the deck's Chalfont slides were updated to the re-run numbers the same night.

Registration audit itself: `docs/pipeline/08-interactive-viewer.md` ("Why step 1 is brain to brain"), `external_chalfont/qc/asl2t1_v1_vs_v2.csv`, `visual_analysis/registration_audit/`. The interpretation is the one this audit already gave: the voxel-cluster rule sits at chance and is unstable to a median 1.3 deg / 1.2 mm change of the rigid fit, while region-mean statistics and the structural prior are not.

**Step-1 polish tried and rejected (2026-11-19):** an optimum check (+-1 deg / +-1 mm nudges, `external_chalfont/qc/asl2t1_optimum.csv`) suggested a +1 mm slice-direction residual in 54/169, and a bounded coordinate descent on the CBF-cortex correlation (`chalfont_io.py step1polish`, now audit-only) moved 80 matrices (median 0.6 deg / 1.1 mm) and was run through the whole chain once. A viewer check of N052/D010 then showed more CBF in the ventricles; on checks the polish does not optimise (CBF in a 1-3 mm shell outside the T1 brain, CBF in the lateral ventricles, both / cortex) it made 42/80 and 61/80 subjects worse (3 and 8 better), while only the gray/white contrast, which tracks its own objective, improved (77/80): it overfits its metric. BBR vs the original matrices passes the same checks (shell better 119/169, worse 7; ventricles 49/49). The polished matrices are in `external_chalfont/qc/asl2t1_polish_rejected/` (with README); checks in `qc/asl2t1_polish_independent_check.csv` and `qc/asl2t1_bbr_independent_check.csv`. The BBR matrices were restored and the chain re-run (2026-11-19 evening). Lesson: never accept a registration refinement on the metric it optimises; score it on an independent one (CBF outside the brain, ventricles).

## 16. Region-level reference, direction at the lesion and a label check (2026-12-02)

Question: the maps name regions; which files can verify a named region, and how is the side decided when an abnormality can be hypo- or hyperperfused?

**Reference available.** In-house: text only (thesis Tables 11 and 14, private `Dataset/reference_sources.csv`); a structure is named for 11 of 13
unilateral patients; no lesion mask, electrode coordinates or post-operative image. Chalfont: `ez_lobe` in `external_chalfont/metadata/subjects.csv`
(one lobe in 72 of 93) and hand-drawn lesion masks on the native T1 for 46 of the 93 analysed patients
(`multimodal/chalfont/data14/gavin/data.lesion.masks/`), warped to the symmetric template with each subject's fnirt warp
(`external_chalfont/lesions_sym/`). Nothing beyond lobe text for the 47 MRI-negative patients.

**Method** (`scripts/audit/perfusion_z_lateralization.py --dataset chalfont --lesions`): for each mask M, its mirror M' and an 8-mm shell, the same
quantities in the patient and in the 66 leave-one-out controls: CBF asymmetry of M vs M' as a z against the same mask in controls (offset-free
direction), the pipeline's own direction rule on the median perfusion z of M and M', the share of M with |zAI| >= 1.96, clusters touching M, the rank
of the largest cluster pair touching M + shell, and whether the named regions (report's largest cluster; three regions with the largest flagged
share) are regions of the lesion. In-house (`--dataset inhouse --lesions`): words of the record -> region pairs, regional z_LI against the band's controls.

**Results** (44 masks on the label side).

| Question | Patients | Same place in controls |
|---|---|---|
| Lesion CBF lower than its mirror | 37/44 (sign p = 5e-6) | centred by construction |
| beyond the control range: hypo / hyper | 10 / 1 (the hyper lesion is a dysplasia; tumours 0/9) | 5 % |
| Pipeline direction rule fires at the lesion (|median z| >= 2) | 0/44 (43 subtle, 1 mixed) | |
| Flagged share of the lesion above the control 95th percentile | 19/44 | 5 % |
| Largest cluster pair at the lesion / one of the three largest | 19/44, 25/44 | 18 %, 34 % |
| Any cluster inside the lesion | 42/44 | 79 % |
| Report's largest cluster names a lesion region | 7/44 | always hippocampus 26/44 |
| Three most-flagged regions include a lesion region (#4 / #3) | 12/44, 18/44 | chance 8 % |

Across the 93 patients the 31 hyper-dominant maps had a whole-brain offset of +0.77 SD and the rule was right in 10, against -0.67 SD and 39 of 62 for
the hypo-dominant maps; the existing rule table already had assume-hypo at 54/93 and hyper-class clusters alone at 15/31. In-house the two tumours
(P025, P026) were hypoperfused in the named region, which was the most asymmetric of the 37 pairs in both.

**Reading.** The direction rule does not assume hypoperfusion, but its hyper branch mostly measures the global offset; at the lesion, interictal flow
was low or within the control range, tumours included (all low-grade). The maps carry signal at the lesion above the control rate, yet the region the
report prints is not the lesion. Caveats: post hoc, lesional patients only, and atrophy or signal void inside a mask lowers CBF irrespective of perfusion.

**Label check.** Mask side = label side in 44/46. D035: left hippocampal sclerosis with right occipital damage (the mask is the occipital lesion).
D062: labelled right from the side column, while the mask, the recruitment log and the hippocampal volumes are left and all ten methods call left;
the reference was fixed before the analysis, so it is kept as recorded and the effect is reported as a sensitivity analysis
(`label_sensitivity()` -> `ez_analysis_mdt/perfz/chalfont/label_sensitivity.csv`, manuscript Table S12): the calls do not depend on the label, so
re-scoring them with D062 as left gives one more correct call for every method (rule 49 -> 50/93, regional z 60 -> 61, calibrated 12/14 -> 13/14,
Flow 64 -> 65, volume 62 -> 63, sequential 67 -> 68), balanced accuracy +0.008 to +0.013 and AUC -0.001 to +0.022. No conclusion changes.
Statistics fitted to the labels (nested leave-one-out, logistic models, Youden cut-offs) were not re-estimated.

## 17. Localization at the region level (2026-12-02)

The lobe score (four lobes) was replaced, where a reference allows, by a score over the 37 region pairs
(`scripts/audit/perfusion_z_lateralization.py --dataset <d> --regions`; outputs `ez_analysis_mdt/perfz/<d>/region_localization*.csv`).

**Reference region.** Regions covering at least 10 % of a drawn lesion (44 external patients), or the structure named in the record: the
'Localisation' column of the SEEG workbook and the recruitment log (20 external patients, 6 tentative) and the MRI finding or invasive result of the
thesis tables (11 in-house). Lobe words (temporal, frontal, posterior temporal, posterior quadrant) name no region: 29 external and 2 in-house
patients have no region-level reference. The patient whose side is under review (D062) is not scored.

**Rankings.** The report's largest clusters; the share of each region with |zAI| >= 1.96 (#4); the share with z_CBF <= -2 on the reference side
(#3); both shares also as a z against the controls; the regional normative z_LI, absolute and towards the reference side. A hit is a reference
region among the first one or three. Null: every control ranked in the same way against the other 65 (external), or chance from the size of the
reference set (median two regions: 5 % and 16 %).

| Ranking | External, all (64): top 1 / top 3 (controls) | Outside the hippocampus (31) | In-house (11) |
|---|---|---|---|
| Report: largest clusters | 10 / 16 | 7 / 10 | 2 / 3 |
| #4 flagged share | 9 / 17 (14 %) | 3 / 8 | 1 / 1 |
| #4 share against controls | 12 / 21 (15 %) | 7 / 9 | no control maps |
| #3 hypoperfused share, reference side | 12 / 24 (16 %) | 6 / 13 | 2 / 2 |
| #3 share against controls | 10 / 24 (11 %) | 5 / 14 (17 %) | no control maps |
| Regional z_LI, absolute | 11 / 13 (13 %) | 9 / 10 | 2 / 2 |
| Regional z_LI, towards the reference side | 11 / 17 (12 %) | 8 / 9 | 2 / 2 |
| Always the hippocampus | 33 / 33 | 0 / 0 | 7 / 7 |

**Reading.** Most rankings exceed the control rate (p <= 0.005 for the share rankings and the signed regional statistic), but a reference region
is among the first three in at most 24 of 64 patients, below always naming the hippocampus (33 of 64). The gain is outside the hippocampus, where
the prior scores nothing and a reference region is found among the first three in up to 14 of 31; hippocampal references are found in at most 12
of 33. In-house only the two tumour patients (P025, P026) are localized. `region_localization_per_patient.csv` lists the three regions each
analysis names for every unilateral patient, with or without a reference.

## 18. Why region-level localization missed the labels, and the calibrated ranking (2026-12-02)

**Causes** (`region_localization_diagnosis.csv`, `region_localization_control_first.csv`):
1. The thalamus, which no reference includes, outranked the reference region in 22 of 64 external and 7 of 11 in-house patients, yet comes
   first in only 5 of 132 control rankings: a patient effect, consistent with ipsilateral thalamic hypometabolism as a remote effect of a
   temporal focus (Choi et al. 2003, Eur J Nucl Med Mol Imaging 30:581, PMID 12557048), but not the focus.
2. The hypoperfused share was ranked as a Gaussian z against controls; a bounded, skewed share gives small regions large z by chance (in
   controls the transverse temporal gyrus came first in 14 % of rankings, against about 3 % for an even ranking).
3. Signal ceiling: the reference region's hypoperfused share exceeded the control 95th percentile in 17 of 64 patients (in-house 3 of 11);
   8 of 9 tumours were within the control range at the drawn lesion (section 16).

**Fixes**, chosen on the 44 drawn lesions and tested on the 20 record references and the 11 in-house patients that did not inform them:
empirical control percentile of the hypoperfused share per region and side; thalamus not a candidate focus; external only, a hippocampus or
amygdala whose FIRST volume asymmetry exceeds the control 95th percentile on the reference side is ranked first. Scoring hyperperfusion as
well (the larger of the two percentiles) was tested and rejected.

| Ranking (top 3; top 1) | All 64 | Development 44 | Held-out 20 (controls) | In-house 11 |
|---|---|---|---|---|
| #3 share, Gaussian z (before) | 24; 10 | 17 | 7 (15 %) | n/a |
| Calibrated perfusion | 33; 15 | 23 | 10 (21 %, p = 0.003) | 2 |
| Calibrated, hypo or hyper | 25; 10 | 17 | 8 | 2 |
| Calibrated + atrophy first | 39; 28 | 30 | 9 (23 %) | n/a |
| Always the hippocampus | 33; 33 | 26 | 7 | 7 |

By pathology (top 3, external): hippocampal sclerosis 7 -> 13 -> 21 of 24, MRI-negative 5 -> 8 of 15, gliosis 4 of 4, tumours 3 of 9 throughout,
dysplasia 3 of 7, cavernoma 2 of 4; the one hyperperfused lesion is ranked first by every calibrated version. In-house nothing changes (controls
from another scanner, no native volumes). The ceiling, not the ranking, now limits localization: most reference regions are not abnormally perfused.

**Tumours (round 3, not adopted).** Two structural candidates were tested in the same development / held-out design: the regional mean,
10th percentile and left-right asymmetry of the brain-median-normalized T1 signal, and a focal statistic (99th percentile of a voxel-wise |z|
of the smoothed 2-mm T1 against the 66 controls), each alone and averaged with the calibrated perfusion ranking. Development 15-22 of 44,
held-out 1-8 of 20, tumours 3-4 of 9: no gain, so neither was adopted. The low-grade tumours are not localized by these data at region level.

**Platform.** The calibrated ranking is label-free for both sides in `ez_analysis_mdt/perfz/<dataset>/region_ranking_report.csv` (all 17
in-house and 99 external patients) and printed in every surgeon report (`06_clinical_interpretation.py`, "WHERE" block; the existing
concordance columns are unchanged) and in viewer option 22.

**In-house (round 4, not adopted).** (a) Atrophy from the MNI-space FreeSurfer segmentations of the 17 patients and 180 controls
(`ez_analysis_mdt/perfz/inhouse/aseg_volume_ai_mni.csv`): after nonlinear normalization the known atrophy is not visible (P017, smaller left
hippocampus on MRI, has the larger left hippocampus here, +0.030), and the only extreme value is P024's resection cavity (z = 22), so the atrophy
step would add only a meaningless hit. (b) A site-matched reference (each patient's regions ranked against the other 16 in-house patients from the
same scanner): 2 of 11 in the first three, the same two tumours (P025, P026) as with the HCP controls. In-house region-level localization is
limited by the controls' scanner and by the absence of native volumes, not by the ranking.

**What remains unlocalized and why.** External low-grade tumours (3-4 of 9 under every ranking, perfusion within the control range at 8 of 9
drawn lesions), MRI-negative references outside the hippocampus, and 9 of 11 in-house references. Improving them needs information these data
do not contain: same-scanner controls in-house, native-space volumes, peri-ictal or post-ictal scans (when hyperperfusion or focal hypoperfusion
is larger), arrival-time-corrected multi-delay CBF, and a voxel-level reference (drawn lesions, electrodes) for more patients.

**Plain Flow map (round 5, not adopted).** The same region-level analysis on the external cohort's plain Flow map (`--regions --flow`, outputs in
`ez_analysis_mdt/perfz/chalfont_flow/`), which lateralizes better than the TC map, localizes worse with every ranking: calibrated perfusion 26 vs
33 of 64 (held-out 7 vs 10 of 20), with atrophy first 36 vs 39. The TC map stays the source for region-level localization.


## 19. z first, then the asymmetry index (deck slide 6 proposal, 2026-12-09)

Proposal: z(v) = [CBF(v) − μ_CBF(v)]/σ_CBF(v) against the band's controls, then AI(v) = [z(v) − z(v̄)]/[z(v) + z(v̄)]
(the reverse of the pipeline's order, which takes the AI of CBF and then z-scores it). Section 14 had already scored the
difference z(v) − z(v̄) (`zdiff_*`). The ratio form was new. Added to `scripts/audit/ai_definitions.py` as `zratio_raw/_gm` (literal) and
`zabs_raw/_gm` = (z − z̄)/(|z| + |z̄|) (sign-safe repair, bounded ±1). Every form is z-scored again against the leave-one-out controls and scored
identically (both cohorts re-run 2026-12-09 on the BBR features; earlier rows reproduce exactly; `summary.csv` now keeps the other cohort's rows when one
cohort is re-run, which had dropped the in-house rows on 2026-11-19).

| Form | Chalfont regional temporal / all-37 (sign of 93) | Chalfont voxel 8 mm temporal / all | In-house regional temporal / all-37 (of 13) |
|---|---|---|---|
| AI of CBF, then z (pipeline) | 60 / 61 (calibrated 12/14, 11/13) | 60 / 57 | 8 / 8 |
| z_L − z_R, then z | 61 / 63 | 55 / 56 | 9 / 8 |
| (z_L − z_R)/(z_L + z_R) literal | **46 / 45** (below the majority baseline 50) | 54 / 54 | 5 / 6 |
| same on CBF/GM mean | 48 / 51 | **38 / 39** | 7 / 7 |
| (z_L − z_R)/(\|z_L\| + \|z_R\|) | 60 / 60, but 1 and 3 calibrated calls | 52 / 58 | 9 / 8 |

Detection AUC 0.43–0.59 for every z-first form (in-house 0.39–0.72 at n = 13); best balanced point ≤ 0.46. **The literal ratio is not a valid
asymmetry index:** z is centred on 0 in controls, so z + z̄ crosses zero; where both sides are below the control mean the denominator is negative and the
sign inverts (left lower reads as left higher). Its sign disagrees with z_L − z_R in 43–59 % of patients and of controls alike (a coin toss), and at
0.8 mm the denominator is below 0.25 in 12–13 % and negative in 53–55 % of control voxel pairs. The sign-safe form keeps the sign of the difference but
divides away its magnitude (±1 whenever one side is near 0), so its controls fill the scale and calibration calls almost nobody.

**Native 0.8-mm noise budget of the z-first difference** (`python scripts/audit/voxel_noise_budget.py zfirst` →
`ez_analysis_mdt/audit/ai_definitions/zfirst_noise_budget_FM_40_59.csv`; 60 controls, leave-one-out z, each pair once): CV of CBF 0.45 (temporal 0.54),
correlation of z(v) with z(v̄) across controls 0.28, control SD of z_L − z_R 1.26 (≈ √(2(1 − ρ)) = 1.20). One side with a fraction f less flow moves the
difference by f/CV, so a second-level z of 4 needs f = 4·SD·CV: **GM 227 %, hippocampus 226 %, temporal cortex 288 %**, against 230 / 221 / 278 % for the
pipeline's AI-then-z (§3.1). z = 2 still needs 113–144 %. Dividing by the control σ before or after the difference changes the units, not the
signal-to-noise: at the voxel level the order of the operations cannot rescue a 10–20 % interictal asymmetry, which is why §5 aggregates (8-mm smoothing,
ROI means) instead. Verdict: z first then the difference = equivalent to the current method (kept as `zdiff`); the ratio form of z = worse than chance on
the external cohort, do not use. Test `test_z_first_asymmetry_forms`.

### 19.1 The repaired z-first index, adopted as the principal regional statistic (2026-12-09)

Request: get the best out of the z-first forms, fix what fails, re-run and list the results. The failure of the literal ratio is the denominator, so the
repair keeps the proposal's order (z against the controls first, asymmetry second) and replaces the denominator by one that cannot change sign: each
side's z is converted to a control percentile P = Φ(z), 0 < P < 1.

    z_s,i = (CBF_s,i − μ_s,i)/σ_s,i  (s = L, R; region pair i; same-cohort controls, leave-one-out for a control)
    AI_z,i = (P_L,i − P_R,i)/(P_L,i + P_R,i),  P = Φ(z)
    z̄_AIz = mean over the 37 pairs of (AI_z,i − μ_AIz,i)/σ_AIz,i        negative = left lower = predict left

Code: `scripts/v2/analyze_v2.py` (`side_vector`, `z_first_index`, statistics `Z_mesial/Z_temporal/Z_all37` beside the LI-first `R_*`),
`scripts/audit/ai_definitions.py` (`zphi_raw/_gm`, `selection()`, `paired()`), `scripts/v2/multimetric_comparison.py`, `scripts/audit/volume_ai_chalfont.py
--stat Z_all37`, `interactive_viewer.py` (methods `zfirst`, `zfirst_cal`, `zfirst_flow`, `sequential_zfirst`; option 22 prints the index).

**All variants, external cohort (93 unilateral, majority side 50/93 = 0.54; 66 leave-one-out controls) and in-house (13, majority 8/13):**

| Form (regional unless stated) | External sign | Bal. acc. | Calibrated calls (correct/made) | In-house sign |
|---|---|---|---|---|
| LI of CBF, then z; temporal mean (earlier principal) | 60/93 | 0.64 | 12/14 | 8/13 |
| LI of CBF, then z; all 37 | 61/93 | 0.65 | 11/13 | 8/13 |
| z first, z_L − z_R; temporal / all 37 | 61 / 63 | 0.65 / 0.68 | 7/9 / 9/12 | 9 / 8 |
| z first, literal ratio; temporal / all 37 | 46 / 45 | 0.48 / 0.48 (below baseline) | 5/7 / 6/9 | 5 / 6 |
| z first, \|z\| ratio; temporal / all 37 | 60 / 60 | 0.64 | 1/1 / 3/3 | 9 / 8 |
| **z first, percentile ratio; all 37 (adopted)** | **65/93** | **0.70** | **12/14** | **9/13** |
| same; temporal / mesial | 58 / 59 | 0.62 / 0.63 | 9/11 / 7/11 | 8 / 8 |
| same, plain Flow map | 64/93 | 0.68 | 6/7 | n/a |
| Volume call where calibrated, else z-first sign | 67/93 | 0.72 | 31/39 | n/a |
| Volume call, else Flow LI-first sign (earlier best) | 67/93 | 0.72 | 32/39 | n/a |
| Two-feature logistic volume + z-first, LOO (TC / Flow) | 63 / 66 | 0.68 / 0.72 | 22/29 / 21/26 | n/a |
| Voxel 8-mm mass, all z-first forms and thresholds | 34–63/93 | ≤ 0.67 | — | 4–9 |

Adopted form in detail: AUC 0.71 (0.60–0.81), Wilson 60–78 %, exact p = 0.001 against the baseline, per side 28/43 left and 37/50 right, LR⁺ 2.3,
κ 0.39; MRI-negative 32/47 (p = 0.009), lesional 33/46, temporal 37/49, frontal 13/21, resected 10/12, HS 18/25. Calibrated (|z̄| ≥ 1.18, observed control
FP 0.06): 14 calls, 12 correct (LR⁺ 6.1, κ 0.71; wrong D019, a hyperperfused FCD, and N019); detection AUC 0.57 (0.48–0.65), best balanced point 0.45, so
the sensitivity/specificity ceiling of §13 stands. In-house 9/13 (0.68), one calibrated call (P027, wrong). Wrong calls inside the control range 26/28;
accuracy beyond the range 12/14, inside 53/79. Bilateral/unclear patients: calibrated z-first calls none in-house (LI-first: P020), N027 externally.

**How much of the gain is real.** Paired on the same 93 patients: against LI-first temporal 11 gained / 6 lost (McNemar p = 0.33), against LI-first
all-37 7 / 3 (p = 0.34), against the z difference 4 / 2 (p = 0.69). Split-half selection over the 132 variants (definition × scale × set), 200 splits:
the variant chosen on one half scores 0.60 (0.47–0.72) on the other, against 0.59 for the asymmetry-first family; the percentile ratio is the pick in
30 % of splits. The calibrated calls (12/14) and the sequential rule (67/93) do not change. Reading: the percentile ratio is the best single perfusion
statistic numerically and is internally consistent (higher AUC, MRI-negative patients, both sides called), but its advantage is within the selection
margin; it is reported as post hoc and in-sample, with the LI-first statistic beside it. The pre-specified voxel rule (49/93) stays the pre-specified result.

Deliverables: manuscript Eq. 4 (`eq:aiz`), Table S10 (`tab:formulas`: every statistic with its formula and decision rule), `tab:enhanced`,
`sec:indexform` (Table S19, Figs S7 `figS_zfirst_forms` and S8 `figS_zfirst_steps`), league / cross-cohort / misdetected / label-sensitivity tables;
deck slides 6–10 (notation, Formulas 1/4–4/4), 22–23 (index form), 46–47 (result, step by step), 63, 65–67, 71, 77, 83 (114-slide numbering).
Tests `test_z_first_asymmetry_forms`, `test_z_first_index_is_the_principal_regional_statistic`, `test_regional_normative_equals_v2_table`.

### 19.2 Formulas in the method tables and the second audit of the deliverables (2026-12-09)

Every method table now carries the formula of what was computed, taken from the code: main Table 2 (nine aggregation scores, `05_roi_discrimination.py`),
main Table 3 (voxel-wise rules: `scripts/clinical_stratified_analysis.py::predict`, `02_compute_zai.py::_classify_direction`,
`06_clinical_interpretation.py::_compute_confidence`), main Table 4 caption (metrics, `scripts/v2/multimetric_comparison.py::metrics`), Table S3 (retention
rule of M1–M13, `src/thresholding.py`), Table S10 (implementation notes), Table S22 (statistic and call of every model); deck slides 7–10.

A read-only audit of both deliverables against the outputs found secondary values that were stale or over-general; all corrected:

| Item | Was | Is (source) |
|---|---|---|
| Patients right in at most one method | 13 of 93 | 12 (`misdetected/chalfont/cases.csv`, `n_right <= 1`) |
| Agreement of calls inside the control range | 56–65 % | 56–67 % (z-first 53/79, Flow 58/86) |
| Selection optimism "bounds the z-first estimate" | 0–6 patients | 0–6 applies to the LI-first candidates of the nested leave-one-out; z-first: split-half 0.60 against 0.70 in-sample |
| Direct z ratio, regional | 45–46/93 | 45–46/93 temporal and all-37; mesial 51/93 |
| AI against LI, largest difference in z | 4e-13 voxel | 3e-12 (in-house 2.1e-12, Chalfont 3.3e-13, Flow 3.8e-13) |
| Calibrated regional precision between cohorts | Fisher p = 0.05 | 0.05 for LI-first (12/14 vs 0/2), 0.20 for z-first (12/14 vs 0/1) |
| Sequential rule, bootstrap CI | 0.62–0.81 | 0.63–0.81 (`v2/cross_cohort/methods.csv`) |
| Sequential rule, left-versus-right AUC | 0.78 (0.69–0.87), not reproducible | 0.77 (0.67–0.86) Flow LI-first, 0.76 (0.66–0.85) z-first; now written by `volume_ai_chalfont.py` (`lateralization_auc`: selected statistic / its control threshold) |
| Fig. 5 | LI-first curves only; thesis marker hard-coded (26 of 36 calls, 35 % of controls) | z-first curve added (`sens_spec_operating_points.py` scores `Z_all37`: detection AUC 0.57 external, 0.53 in-house; sensitivity 0.19 at specificity 0.80); marker read from the outputs (29 right, 11 wrong, 32 % of controls) |
| In-house range of always-calling methods | 7–9 of 13 | 6–9 (analysis 3: 6) |

An independent read-only audit of the new formula columns against the code then found that the supplement's thresholding definitions (written earlier) did not
match `src/thresholding.py`; text and Table S3 now follow the code:

| Method | Manuscript said | Code (`src/thresholding.py`) |
|---|---|---|
| M1, M5 | threshold on zAI | zAI re-standardized across the analysis mask (`AsymData.zscore`) |
| M2 | clusters >= 50 voxels | `M2_MIN_CLUSTER = 10` |
| M3, M4 | two-tailed Gaussian p | p = 2 SF(abs(z) / sigma0), sigma0 = sqrt(pi/2) x mean of the lower half of abs(z), within Q |
| M6 | primary p = 0.001, GRF cluster alpha 0.05 | clusters at the 85th percentile within Q, extent >= k_min from the estimated smoothness (alpha 0.05, 10-2000 voxels); `M6_VOXEL_PTHRESH` unused |
| M7 | size above the 95th percentile | size >= that percentile; values permuted across voxels |
| M8, M12 | two-component mixture, Bayes boundary | three components, posterior of the highest-mean component > 0.5, clusters >= 10 |
| M11 | M5 within Q | TFCE of abs(zAI) (not re-standardized) within Q, step max/200 |
| Q | inside the control coverage mask | CBF of the voxel and of its mirror > 10 % of the patient's median brain CBF |

Other corrections from the same audit: primary-rule grades as coded (ratio strictly > 3 for strong; weak >= 1.05 or extratemporal only, the latter unilateral or
>= 2x; otherwise bilateral); the superscripts of the rule tables count patients with no retained cluster pair, and patients within the 5 % band (in-house at most
2, external at most 7 per cell) are counted as incorrect; league table: the cluster-size null's always-call column is the cluster call, else the sign of the
LI-first temporal statistic (60/93; in-house 9/13), and the analysis-3 calibrated cell is the temporal mean-z rule (13 called, 10 correct; the hypo-volume rule
7 / 6); CV-ratio AUC interval 0.28-0.95 (stratified bootstrap now written by `scripts/per_index_discrimination.py`); the constant "always majority" call has
AUC 0.50 (`scripts/v2/multimetric_comparison.py`). Symbols made unique: W_s = cluster volume per side, V_s = hippocampal volume, T / T_m = the 11 temporal /
4 mesial pairs of Pipeline A (the post hoc estimators use 10 and 2), LI_M = z-mass index.


### 19.3 The z-first form per voxel (2026-12-09)

The overview diagram (manuscript Fig. 1, box B) now also writes the z-first order for the voxel-wise pipeline:
z(v) = [CBF(v) − μ(v)]/σ(v), P(v) = Φ(z(v)), AI_z(v) = [P(v) − P(v̄)]/[P(v) + P(v̄)], then z against the controls' AI_z(v).
This is the `zphi_raw` voxel definition already scored in `scripts/audit/ai_definitions.py` (8-mm maps on the 2.4-mm mirror grid, hypoperfused
z-mass at |z| ≥ 2 in the 37-pair scope, leave-one-out controls); no new analysis was run, the paired comparison was added to `paired.csv`.

| Cohort | z first per voxel | asymmetry first per voxel | gained / lost | exact McNemar p | calibrated calls (z first) |
|---|---|---|---|---|---|
| External, TC flow (93) | 59 (0.63) | 57 (0.61) | 4 / 2 | 0.69 | 1 made, 1 correct (control FP 0.08) |
| External, plain Flow (93) | 57 (0.61) | 58 (0.62) | 2 / 3 | 1.00 | 1 made, 1 correct |
| In-house (13) | 9 (0.64) | 8 (0.58) | 1 / 0 | 1.00 | 1 made, 1 correct |

Reading: at the voxel scale the order of the two operations makes no detectable difference, in agreement with the native-resolution noise budget
of §19 (z = 4 needs 227 % z first vs 230 % asymmetry first). The diagram therefore labels the form as the 8-mm variant; the production cluster rule
(`02_compute_zai.py`, `06_clinical_interpretation.py`) is unchanged and still uses the asymmetry-first z_AI. The direct ratio
[z(v) − z(v̄)]/[z(v) + z(v̄)] is not drawn: its denominator is negative in 53–55 % of control voxel pairs.


## 20. The three best-ranked indices carried through every stage (index cascade, 2026-12-09)

**Question (user goal).** The planned index is the laterality index LI, which is fifth in the in-house ranking of the 15 indices
(manuscript Table S2: weaker side first, then balanced accuracy, then AUC). Would one of the better-ranked indices have led to a better
end result? `python scripts/audit/ai_definitions.py --cascade` (`index_cascade()`, `cascade_selection_stability()`; needs the within-region
voxel SD from `scripts/v2/prep_subject_features.py --roi-sd`) → `ez_analysis_mdt/audit/ai_definitions/index_cascade.csv`,
`index_cascade_per_subject.csv`. The three best-ranked indices (Glass's delta (L − R)/s_R, the difference L − R, the ratio L/R) are selected
on the 13 in-house patients only and carried, beside LI, through: (1) the six signed aggregation scores without controls (in-house,
leave-one-out); (2) the index per region pair, referenced to the controls, averaged over a set of pairs, sign = side, calibrated call beyond
the 95th percentile of leave-one-out controls; (3) the same shape after each side was referenced to the controls first; (4) the sequential
rule with hippocampal volume first; (5) the hypoperfused mass per voxel on 8-mm maps. The two indices with the highest in-house AUC (CV ratio,
within-patient z of LI) are carried for comparison; the third (hyperperfusion ratio) is direction-blind and cannot name a side.

| Stage | LI | Glass's Δ | L − R | L / R | CV ratio | z of LI |
|---|---|---|---|---|---|---|
| 0  In-house ranking of the 15 indices (13 patients): rank; left, right correct; AUC | rank 5: 7/8, 2/5; 0.50 | rank 1: 6/8, 3/5; 0.55 | rank 2: 6/8, 3/5; 0.53 | rank 3: 6/8, 3/5; 0.53 | rank 4: 8/8, 2/5; 0.65 | rank 12: 3/8, 5/5; 0.62 |
| 1  In-house, six aggregation scores without controls: leave-one-out correct of 13, range | 0–8 | 0–9 | 0–7 | 0–8 | 4–8 | 0–7 |
| 2  External, index first, then z against controls, temporal pairs: correct of 93 (balanced accuracy) | 60 (0.64) | 59 (0.63) | 60 (0.64) | 61 (0.65) | 38 (0.40) | 46 (0.49) |
| calibrated calls, temporal pairs: correct / made | 12/14 | 11/14 | 10/12 | 11/13 | 1/12 | 6/9 |
| 2  External, index first, then z against controls, all 37 pairs: correct of 93 (balanced accuracy) | 61 (0.65) | 61 (0.65) | 60 (0.64) | 62 (0.66) | 40 (0.43) | – |
| calibrated calls, all 37 pairs: correct / made | 11/13 | 14/16 | 9/12 | 12/14 | 4/12 | – |
| mesial pairs, sign as selected in-house; with the opposite sign | – | – | – | – | 32; 61 | – |
| 2  In-house, same statistic, all 37 pairs: correct of 13 (balanced accuracy) | 8 (0.57) | 8 (0.57) | 8 (0.57) | 8 (0.57) | 7 (0.59) | – |
| 3  External, each side referenced to controls first, all 37 pairs | 65 (0.70) | as L − R | 63 (0.68) | 61 (0.66) | – | – |
| calibrated calls: correct / made | 12/14 | as L − R | 9/12 | 8/11 | – | – |
| 4  External, hippocampal volume first, then the stage-3 statistic | 67 (0.72) | as L − R | 66 (0.71) | 63 (0.68) | – | – |
| 5  External, per voxel on 8-mm maps (hypoperfused mass) | 57 (0.61) | – | 56 (0.60) | 57 (0.61) | – | – |

Counts are patients lateralized by sign, of 93 external or 13 in-house unilateral patients, with balanced accuracy; majority side 50/93, 8/13.

**Findings.**
1. **The selection is noise.** All four indices lateralize 9 of 13 in-house patients in-sample (AUC 0.50–0.55), and the same three lead the
   ranking in only 4 of 13 leave-one-out samples.
2. **The three are near-copies of LI once referenced to controls** (Spearman with the LI statistic ≥ 0.99, same sign in ≥ 97 % of
   external subjects), so they end where LI ends: 58–62/93 vs 60–61 at stage 2, 61–63 vs 65 at stage 3, 63–66 vs 67 at stage 4,
   56–57 vs 57 per voxel; largest net change 4 patients, smallest exact McNemar p = 0.29 (Flow map 0.38).
3. **The indices that carry different information do not transfer.** The CV ratio was selected in-house with the orientation "lower on the
   EZ side", which for similar voxel SDs means *higher* perfusion on that side; externally that orientation gives 32–40/93
   (the opposite, physiologically expected sign 53–61). The within-patient z of LI gives 45–46/93.

**Caveats (independent read-only audit, all applied).** Stage 1 is not comparable with the later stages (Pipeline A uses 11 temporal / 4
mesial pairs and refits orientation and cut in every fold). Glass's delta has no z-first form of its own; its stage 3–4 entries are those of
the difference and are marked as shared. The percentile ratio P_L/P_R − 1 is not antisymmetric and calls the left side more often, so part of
its deficit is structural. The LI shape leads only for the 37-pair z-first statistic, which was itself chosen on these 93 patients (temporal
pairs: difference of z 61, LI shape 58). The external cohort is a held-out test of the *choice of index* only; the z-first reference, the
37-pair set and the sequential rule were developed on it. **Reading:** the form of the regional index does not limit lateralization; reference
to same-scanner controls, regional averaging and the structural prior do. Manuscript: Methods clause in the regional section, one Results
sentence, supplement paragraph + Table S20 (`tab:cascade`) in the index-form section; deck slide "Index choice: the top three indices end
where LI ends"; test `test_index_cascade_top_three_indices_end_where_li_ends`.

## 21. Age matching of the control reference in the external cohort (2026-12-09)

**Question.** In-house, every patient is compared with the 60 HCP controls of the same 20-year age band. In the external cohort all 66
same-scanner controls form one reference (`band_policy = all`, fixed in `scripts/chalfont/CHALFONT_PLAN.md` before any result; the plan
lists age-band references as a sensitivity analysis). Should the external cohort follow the in-house design?

**What was run** (`python scripts/audit/ai_definitions.py --age` → `ez_analysis_mdt/audit/ai_definitions/age_reference.csv`,
`age_reference_per_subject.csv`, `age_reference_diagnostics.csv`; test
`test_age_reference_bands_and_age_adjustment_do_not_change_the_external_result`). Three references, same features, same statistics:

| Reference | Definition | Controls behind a patient |
|---|---|---|
| pooled (as run) | all 66 controls | 66 |
| age bands (in-house design) | `dataset_config.configure("chalfont", band_policy="specific")`: CH_20_39, CH_40_59; a band with fewer than 20 controls is not used | 29 for 60 patients, 27 for 19; the 14 patients without a usable age band (13 without a recorded age, one aged 19) keep the pooled 66 |
| age-adjusted | control mean of every regional value a straight line in age, SD of the residuals (n − 2); z-first: the per-side z and the index are both age-adjusted | all 63 controls with a recorded age; a subject without a recorded age keeps the pooled statistic end to end |

Each control is scored once, leave-one-out, in its own band (10 controls stay on the pooled reference: five aged 60 or more, two aged 19,
three without a recorded age); the calibrated threshold is the 95th percentile of |statistic| over all 66 scored controls, as in-house.

**Why age could matter.** Age is recorded for 63/66 controls (median 40.5 y, 19.1–66.5) and 80/93 patients (median 34.3 y, 19.4–59.5;
Mann–Whitney p = 0.009). In the controls gray-matter CBF falls with age (Spearman ρ = −0.52, −7.1 % per decade; Flow map −9.4 %), and
71 of the 74 regional side values correlate with age (median |ρ| 0.46). The laterality index does not: 6 of 37 pairs (median |ρ| 0.16).

**Results (TC map; patients lateralized by sign of 93, balanced accuracy; gained / lost against pooled, exact McNemar p).**

| Statistic | Pooled | Age bands | gained / lost (p) | Age-adjusted | gained / lost (p) |
|---|---|---|---|---|---|
| Z-first index, 37 pairs | 65 (0.70) | 62 (0.66) | 1 / 4 (0.38) | 60 (0.63) | 2 / 7 (0.18) |
| calibrated calls, correct / made | 12/14 | 11/13 | – | 15/16 | – |
| LI-first statistic, temporal pairs | 60 (0.64) | 62 (0.66) | 4 / 2 (0.69) | 59 (0.63) | 1 / 2 (1.00) |
| calibrated calls | 12/14 | 13/16 | – | 12/15 | – |
| LI-first statistic, 37 pairs | 61 (0.65) | 62 (0.66) | 3 / 2 (1.00) | 59 (0.63) | 1 / 3 (0.62) |
| calibrated calls | 11/13 | 14/16 | – | 12/15 | – |
| Voxel-wise mass, 8 mm, asymmetry first | 57 (0.61) | 59 (0.63) | 3 / 1 (0.62) | – | – |
| Voxel-wise mass, 8 mm, z first | 59 (0.63) | 59 (0.63) | 4 / 4 (1.00) | – | – |
| Volume first, then z-first index | 67 (0.72) | 65 (0.70) | 1 / 3 (0.62) | 64 (0.68) | 2 / 5 (0.45) |
| Volume first, then LI-first temporal | 64 (0.68) | 64 (0.68) | 2 / 2 (1.00) | 63 (0.67) | 0 / 1 (1.00) |

Flow map: z-first 64 / 62 / 62, LI-first temporal 64 / 63 / 64, 37 pairs 62 / 60 / 62; sequential 67 / 65 / 65 (z-first) and 67 / 67 / 68
(LI-first temporal). By band, z-first index: CH_20_39 39 of 60 (pooled 42), CH_40_59 14 of 19 (14), no band 9 of 14 (9); LI-first temporal
41 (38), 12 (13), 9 (9).
| Cluster rule (pre-specified, full resolution; chain of 2026-12-09) | 49 (0.53) | 56 (0.61) | 13 / 6 (0.17) | – | – |
| &nbsp;&nbsp;healthy controls given a strong or moderate call | 44/66 | 37/66 | – | – | – |
| &nbsp;&nbsp;hyperperfusion-dominant patient maps | 24 | 16 | – | – | – |

**Cluster rule at full resolution** (`run_chalfont_pipeline.sh tc specific` -> `external_chalfont/results_zscore_bands/`; scored by `age_reference_rule()`): the pre-specified cluster rule (clinical tier) agrees in **56 of 93** (balanced accuracy 0.61; left 29 of 43, right 27 of 50) under the age bands against **49 of 93** (0.53) pooled: 20 calls change, 13 gained and 6 lost (exact McNemar p = 0.17). Healthy controls given a strong or moderate call fall from 44 to 37 of 66 (67 % to 56 %) and hyperperfusion-dominant patient maps from 24 to 16. The rule moves more than any regional statistic, in the direction the global offset predicts, but 56 of 93 is not above the majority side (50 of 93; exact one-sided p = 0.13; 59 needed) and more than half of the controls still receive a call. This is the only statistic the age bands move by more than five patients; it does not change the decision (pooled reference pre-specified, change not significant, bands of 27-29 controls), but it supports a normative model of the control mean and variance against age as the next refinement of the voxel-wise pipeline.

**Findings.**
1. **No gain, no significant change.** For the regional and 8-mm statistics of the table the side changes in 3–9 of 93 patients (the full-resolution cluster rule: 20, see above), and every changed call is a
   near-tie (pooled |statistic| ≤ 0.17 against a calibrated threshold of about 1.2). Smallest exact McNemar p = 0.18 among them (0.17 for the cluster rule) and 0.06
   over all 52 comparisons written to the CSV (LI-first mesial, age-adjusted, 0 gained / 5 lost), which is what chance gives. With about
   ten discordant patients the test needs at least nine to go one way, so this is not evidence of equivalence: a difference of up to about
   ten percentage points cannot be excluded.
2. **The z-first index falls under both references and on both maps** (TC −3 / −5, Flow −2 / −2); its changed calls move to the right side
   (4 of 5 with bands, 9 of 9 age-adjusted: left sensitivity falls, right sensitivity stays). The LI-first statistics move by at most two
   patients in either direction. Under age-matched controls the two forms agree in the same number of patients (60–62 vs 59–62), so the
   index is better quoted as **60–65 of 93**; this matches its split-half estimate (0.60) and the non-significant gain over LI-first
   (McNemar p = 0.33, section 19). The index was selected under the pooled reference.
3. **The z-first index is not free of the global offset.** Its magnitude rises as the subject's gray-matter CBF falls (Spearman ρ = −0.45
   in patients, −0.47 in controls; LI-first 37-pair statistic −0.13 and −0.16), because the percentile ratio is steeper when both sides lie
   below the control mean. This is why it responds to the reference and LI hardly does.
4. **Age acts on the spread of the statistic.** Control |statistic| against age: ρ = 0.39 (z-first), 0.37 (LI-first temporal), 0.32
   (37 pairs). Control SD of the z-first index: 0.36 at 20–39 y against 0.92 from 40 y; under the pooled reference its four calibrated
   false positives are all 40 or older (0 of 29 vs 4 of 32). Bands balance them (2 and 2; ρ falls to 0.22). A reference range that widens
   with age would make the calibrated call equally strict at every age; it does not change the side.
5. **One-sided statistics do depend on the reference.** The patients' median gray-matter CBF is 5.3 % below the pooled control mean, 9.3 %
   below the mean of the controls of their band and 7.1 % below the age-adjusted mean (in SD units −0.28 / −0.48 / −0.42, but the SD differs
   by reference). Patients more than 1 SD above the reference: 12 / 7 / 8; more than 1 SD below: 23 / 27 / 30. The pooled reference
   understates the global deficit of the younger patients, which bears on the perfusion z-score (#3) and the hypo / hyper class.

**Caveats (independent read-only audit, all applied).** The audit reproduced every number with an independent implementation (regional,
sequential and 8-mm voxel statistics, both maps) and found no leakage and no band-assignment error. Its corrections: (i) the band reference
is a hybrid, not the in-house design (14 patients and 10 controls stay on the pooled controls; 27–29 controls per band against 60 in-house);
(ii) the first version of the age-adjusted z-first statistic mixed references for subjects without a recorded age (pooled per-side z, then an
age-adjusted control index); they now keep the pooled statistic end to end, which changed 59 to 60 of 93 (N048 no longer flips); (iii)
"age matching costs precision without removing a bias" is not shown and was dropped: the lowest counts come from the age-adjusted reference,
which keeps 63 controls, and the young band's LI SD is 0.87 of the pooled one; (iv) "not significant" is not "equivalent" (power: finding 1);
(v) the nested leave-one-out variant (a control also removed from the other controls' first-level reference) moves the threshold from 1.18
to 1.13 and changes no calibrated call.

**Decision.** The pooled reference stays the primary one: it was fixed before the outputs existed, a band halves the control sample, and 13
patients have no recorded age. The age-matched references are reported as a sensitivity analysis (manuscript: Methods pointer, one sentence
in the Results paragraph on selection, supplement paragraph and Table `tab:age_reference` in the section on method performance by cohort;
deck slide "Age-matched controls for the external cohort: no gain"). Refinement that the data cannot yet support: a normative model of the
control mean and variance against age, fitted to more controls than 66.
