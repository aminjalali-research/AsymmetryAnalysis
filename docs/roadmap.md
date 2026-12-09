# Roadmap

This document outlines the planned trajectory of AsymmetryAnalysis beyond the current manuscript submission. It is intentionally written for three audiences:

- **Open-source visitors** evaluating whether to depend on the toolkit.
- **Future co-authors** considering extensions.
- **Reviewers** assessing whether the framework has a credible path to broader clinical impact.

Items are grouped by horizon. Within each section, items are unordered — priorities will shift with data availability and collaborator interest.

---

## Recently delivered (2026-11-18 to 2026-12-09)

- ✅ **External ASL-to-T1 step re-estimated** with boundary-based registration and the whole external chain re-run; scored on independent checks (CBF outside the brain and in the ventricles). Current external numbers: pre-specified voxel rule 49/93 (balanced accuracy 0.53; majority side 50/93), strong or moderate call in 44/66 (67%) of leave-one-out controls.
- ✅ **Control-referenced regional index, z first** (`scripts/v2/analyze_v2.py::z_first_index`): each side z-scored against the controls, control percentiles compared, mean over 37 pairs. External 65/93 (0.70, AUC 0.71), calibrated calls 12/14; MRI-negative 32/47; in-house 9/13. Post hoc: gain over the LI-first statistic (60/93, 0.64) within the selection margin (split-half 0.60).
- ✅ **Sequential structural-perfusion rule** (`scripts/audit/volume_ai_chalfont.py`): hippocampal volume asymmetry (FSL FIRST) read first, the regional index otherwise: 67/93 (0.72).
- ✅ **Order of operations audited** (`scripts/audit/ai_definitions.py`): twelve index forms at the regional and the 8-mm voxel scale. The direct ratio of z-scores is not a valid index (45–46/93); per voxel the z-first form equals the asymmetry-first one (59 vs 57 of 93, p = 0.69).
- ✅ **Region-level reference and localization** (`scripts/audit/perfusion_z_lateralization.py --lesions / --regions / --atlas`): 44 drawn lesion masks, calibrated region ranking (top 3 in 33/64, 39/64 with the atrophy prior), regional topography of the abnormality.
- ✅ **Methods by cohort** (`scripts/v2/multimetric_comparison.py --cross`), misdetected-case analysis and viewer tour (`interactive_viewer.py --misses`, `--tour`).
- ✅ **Index choice tested end to end** (`scripts/audit/ai_definitions.py --cascade`): the three indices ranked best in-house, carried beside LI through every later stage, end where LI ends (LI-first regional 58–62 vs 60–61 of 93; z-first 61–63 vs 65; with volume first 63–66 vs 67; per voxel on 8-mm maps 56–57 vs 57; majority side 50/93; smallest paired exact McNemar p = 0.29). The CV ratio reverses its orientation externally (32–40/93 as selected in-house).
- ✅ **Age-matched control reference for the external cohort** (`scripts/audit/ai_definitions.py --age`; `run_chalfont_pipeline.sh tc specific` for the full-resolution rule): 20-year bands as in-house, or an age-adjusted reference. No gain and no significant change: z-first index 62 (balanced accuracy 0.66) / 60 (0.63) vs 65 (0.70) pooled, LI-first 59–62 vs 60–61, sequential rule 65 / 64 vs 67 (majority side 50/93; smallest p = 0.18; 93 patients cannot show equivalence). The pooled reference stays primary and the z-first index is best quoted as 60–65 of 93. The full-resolution cluster rule under the age bands agrees in 56 of 93 (0.61) against 49 (0.53) pooled (13 gained, 6 lost, p = 0.17; controls called 37 vs 44 of 66): not significant and not above the majority side, but the largest movement of any statistic (`external_chalfont/results_zscore_bands/`). Open: a normative model of control mean and variance against age needs more controls than 66.

## Delivered 2026-10-20

The external-cohort numbers in this block were obtained with the first ASL-to-T1 matrices; the block above gives the current ones.


- ✅ **Methods audit** (`docs/audit/METHODS_AUDIT_2026-10-20.md`): voxel noise budget (control SD of AI 55–70% at 0.8 mm), direction class shown to track the global CBF offset from off-site controls, tier definition documented as implemented, mirror SD pooling shown to be a no-op, two independent code reviews applied.
- ✅ **External validation on the Chalfont cohort** (`--dataset chalfont`, `scripts/chalfont/`): pre-specified endpoint 58/93 (0.63) with a 56% control false-positive rate for strong/moderate calls.
- ✅ **Enhanced estimators** (`scripts/v2/`): regional normative LI z and 8-mm smoothed z-mass with leave-one-out calibration; 61/93 (0.65, AUC 0.69), 12/13 calibrated calls; multi-metric comparison with Pareto front; exploratory antisymmetric classifier (no gain).
- ✅ **Validity rule in `02_compute_zai.py`** (both mirror voxels > 0): removes the ±20 clip saturation; in-house results re-derived.
- ✅ **Memory-safe execution** (`scripts/run_capped.sh`), step-01 memory fix (14.5 GB → 1 GB per job).
- ✅ **Manuscript figures** redrawn (framework, calibration, z-map lightbox cases, enhanced estimator, external cohort, workflow) with `scripts/make_manuscript_figures.py`.

## Next (from the audit)

- Outcome-defined reference sides (resection + ≥ 1-year follow-up) and recorded time since last seizure and medication.
- Acquisition signal: more averages, background suppression, multi-delay transit-time maps; partial-volume correction (tried on the external cohort on 2026-11-04 with the available tissue maps: no gain).
- Same-scanner controls for every site; global normalization before any absolute-CBF comparison.
- Per-region calibrated report (toward localization): a calibrated region ranking is in every patient report since 2026-12-02; validation against resection volumes is open.
- Combination with structural asymmetry (hippocampal volume): delivered for the external cohort as the sequential rule above (native-space volumes are not available in-house); FDG-PET is open.

## Previously delivered (2026-05-06)

- ✅ **Direction-of-abnormality inference replaces polarity-flip rule.** `02_compute_zai.py` now loads control perfusion mean/SD and computes per-cluster `cluster_hemi`, `z_perf_cluster_side`, `z_perf_mirror_side`, `direction_class`, `ez_side_pred`. `06_clinical_interpretation.py` consumes the new columns with legacy fallback. F_20_39 cohort re-run yields 3/5 MDT concordance (P014/P020/P026 agree; P013/P015 disagree). The transition from 4/5 (polarity-flip) → 3/5 (direction-aware) is more honest: P015 was a polarity-flip coincidence masking a real hyperperfusion-dominant phenotype.
- ✅ **Han et al. 2026 SEEG-validated PET Z-map integration** — Han 2026 (n=120, CNS Neurosci Ther doi:10.1002/cns.70876) integrated as the closest methodological precedent. Regional heterogeneity (frontal/parietal κ≈0.65 vs temporal/insular κ≈0.45) explains the P013 mesial-temporal sensitivity gap.
- ✅ **Manuscript reviewer-comment revision** — ASMs terminology, scanner/voxel-size corrections, HCP-ASL pipeline, AI formula consistency, SEAMO funding, MDT consensus rule (no LLM), localization-vs-lateralization Methods+Results, hyperperfusion / post-ictal Discussion subsection, thresholding formulae for M1–M13, public-dataset external-validation candidates (OpenNeuro ds004199, IDEAS ds005602), bibliography modernized to 2020–2026.
- ✅ **README comprehensive rewrite + GitHub push** (commit `93db26f`). Manuscript stays private; only code/docs public.

## Short-term (next 1–3 months)

These items are scoped, well-understood, and gated mostly on data and routine engineering effort. The list was written in 2026-05; items struck through were completed or superseded by 2026-12-09.

- ~~**Acquire and process the remaining eight control demographic groups.**~~ Superseded: the controls are three sex-pooled bands of 60 (`FM_20_39`, `FM_40_59`, `FM_60_79`; 180 controls) and all 17 patients have been analyzed under Pipeline B since 2026-06-23. The per-sex groups do not exist — see [docs/data/layout.md](data/layout.md).
- ~~**Pipeline A vs Pipeline B concordance analysis.**~~ Done (`scripts/clinical_stratified_analysis.py`, 13 unilateral patients): voxel-wise primary rule 7/13 (balanced accuracy 0.55), regional leave-one-out 8/13, always left 8/13 (0.50).
- ~~**Generate Pipeline B figures.**~~ Done: case montages in `scripts/make_manuscript_figures.py` (`fig3_cases`, `case_montage`) and per-patient views with `interactive_viewer.py --png`.
- ~~**Public-dataset external validation.**~~ Superseded: ds004199 and ds005602 are structural-only; external validation was done on the Chalfont cohort by collaboration (2026-10-20).
- **Prospective seizure-to-scan-interval collection.** For new patients, record time since last seizure. Required to interpret the direction of a perfusion change; still not recorded. (The hyperperfusion-dominant map of P015 was later shown to track the patient's global CBF offset from the control band, not focal pathology.)
- **Resolve manuscript Table 2 follow-up F-17.** Either implement per-region effect-size aggregation in `05_roi_discrimination.py` so that the three orphan rows (Weighted Cohen's d, Mean Hedges' g, Glass's Δ) are reproducible, or delete those rows and update the surrounding narrative.
- ~~**End-to-end manuscript compile verification.**~~ Done: the manuscript (private, not in this repository) builds with `tectonic` without undefined references.

---

## Mid-term (3–12 months)

These items extend the methodology, broaden validation, and begin clinical integration. Each requires either external collaboration, additional data acquisition, or non-trivial new development.

- **Multi-site validation.** Partly delivered: a first external cohort from another institution and vendor (Chalfont; 3 T GE eASL, 66 same-scanner controls, 93 unilateral patients) has been analyzed since 2026-10-20 (`README.md`). Further sites are open. Harmonization will require explicit protocol comparison, scanner-specific bias estimation, and potentially per-site normative control databases.
- **Head-to-head comparison against FDG-PET.** Several FDG-PET asymmetry biomarkers exist for EZ lateralization (cf. *Neurological Sciences* 2026, DOI 10.1007/s10072-026-08891-y; Boscolo Galazzo 2016 for an explicit ASL/PET methodological template). A subset of patients with both PCASL and FDG-PET would allow a direct sensitivity/specificity comparison and a pooled multimodal index.
- **Surgical outcome prediction.** Following Gennari et al. 2025 (pediatric ASL → seizure freedom), test whether the spatial overlap between Pipeline B's significant zAI cluster and the actual surgical resection cavity (post-operative MRI) predicts Engel-class outcome. This requires post-surgical imaging in operated patients and a longer follow-up window than the current cohort.
- **Surgical workflow integration.** Make the framework usable by surgical-planning teams without command-line proficiency:
  - DICOM export of clinical zAI maps with appropriate study/series tagging so that PACS-integrated workstations display them alongside the pre-operative anatomical study.
  - A 3D Slicer extension wrapping `02_compute_zai.py` and `03_clinical_maps.py` so that a clinician can drop a patient perfusion volume on the canvas and obtain a thresholded overlay.
- **Scanner / protocol robustness study.** Quantify how stable each of the 15 indices and the zAI map are under variation of pCASL post-labeling delay, label duration, and field strength. The current 3T-only protocol is one point in a multi-dimensional acquisition space.

---

## Aspirational (> 12 months)

These items represent the long-term vision. They will require additional funding, sustained collaboration, or technological maturation beyond the scope of any single project.

- **Generalization to other neurological conditions.** Hemispheric perfusion asymmetry is informative beyond epilepsy: in **stroke** (penumbra mapping, contralateral diaschisis), in **dementia** (asymmetric posterior parietal hypoperfusion in Alzheimer's, asymmetric frontotemporal patterns in FTD), and in **traumatic brain injury** (focal contusion-related hypoperfusion). The dual-pipeline framework is not specific to epilepsy; the per-condition challenge is curating an appropriate normative control database and ground-truth labeling protocol.
- **Real-time intraoperative integration.** ASL acquired intraoperatively (with adapted sequences and motion mitigation) could provide near-real-time perfusion feedback during resection. This is beyond current scanner workflow capabilities but is an active research direction.
- **Federated multi-site validation.** A privacy-preserving framework where each site computes per-voxel control statistics locally, shares only the sufficient statistics, and a central server combines them into a global normative database. This would let the framework benefit from cohort scale without ever moving raw imaging data, addressing the data-sharing barriers currently faced by multi-site neuroimaging studies.
- **Pre-trained zAI normative atlas as a community resource.** Release a curated, age- and sex-stratified normative AI database (the contents of `results_zscore/asymmetry/groups/*/`) as a downloadable resource so that other groups can compute zAI on their patients without needing to acquire their own healthy control cohort. This depends on multi-site validation establishing that the normative database transfers across scanners and protocols.
- **Integration with deep-learning lesion detectors.** The current cluster-to-region mapping (`02_compute_zai.py`) operates on anatomical parcellation. A learned mapping that fuses zAI with structural FLAIR/MELDgraph features and outputs patient-specific lesion probability maps could outperform either modality alone, especially in MRI-negative cases (currently the hardest subgroup; see manuscript §3.6 misclassification analysis).

---

## How to contribute

If you are working on an extension that fits one of the items above, open an issue on the GitHub repository (link in `README.md`) describing the planned scope and data sources. The codebase is organized so that new control demographic groups, new asymmetry indices, and new thresholding methods can each be added without touching the canonical pipeline scripts — see `src/calculator.py` and `src/thresholding.py`.

---

## From ZSCORE_ANALYSIS_PLAN.md (consolidated 2026-05-05)

The original z-score-pipeline plan listed implementation tasks that are either now part of the canonical Pipeline B or remain open as roadmap items. This block is dated 2026-05-05: the control design is now three sex-pooled bands of 60, and the viewer menu has 30 options in Methods order (`docs/pipeline/08-interactive-viewer.md`), so the group counts and option numbers below are historical. Items still open are absorbed into the short-term and mid-term sections above. The remainder are noted here for traceability.

### Originally planned, now delivered

- 9-group control demographic database (`F_20_39` available; remaining 8 groups noted as **In processing** — see short-term roadmap).
- Welford-streamed per-voxel mean/SD per group → `01_build_control_normative.py`.
- Per-patient z-score map → `02_compute_zai.py` (now AI-then-z, not z-then-AI; see manuscript notes §1).
- Cluster-to-region mapping using consensus parcellation → `02_compute_zai.py` outputs `cluster_report.csv` and `region_report.csv`.
- 13 thresholding/clustering methods (M1–M13) — implemented in `src/thresholding.py`, with **M11 (Quality+TFCE)** as the empirical winner (score 0.778, coverage ~3.2%).
- Gray-matter-only clinical maps (resolves the "everything highlighted" issue) → `03_clinical_maps.py`.
- Per-patient axial montages and 7 publication figures → `04_publication_figures.py`.
- FSLeyes-based interactive viewer with z-score-pipeline options → `interactive_viewer.py` options 18–20.

### Still open (folded into the short- and mid-term sections above)

- **Cross-patient summary CSV** for Pipeline B: not yet written. Aggregating the per-patient cluster reports into a cohort-level table is part of the Pipeline-A-vs-Pipeline-B concordance analysis (short-term).
- **Per-patient figure renders** for the manuscript Pipeline B section: see short-term item "Generate Pipeline B figures" and manuscript follow-up F-21 (`fig:zai_p013`).
- **Demographic generalization**: the framework's age/sex stratification mirrors the data layout in [docs/data/layout.md](data/layout.md). Mid-term roadmap items "Multi-site validation" and "Scanner / protocol robustness study" address this beyond the current single-site cohort.
