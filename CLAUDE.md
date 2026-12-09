# AsymmetryAnalysis — Project Guide for Claude Code

## What this project does

Clinical neuroimaging research for **epilepsy presurgical evaluation**. It quantifies left-right
perfusion asymmetry on ASL (arterial spin labeling) MRI, compares it with healthy controls, and asks
whether it lateralizes the epileptogenic zone (EZ) and whether each abnormality is hypo- or hyperperfused.

## Current state (2026-10-12, authoritative)

- **Cohort:** 17 patients (P013–P030, **P014 excluded**), labels from Rai 2026 MSc thesis Table 11:
  L=8, R=5, B=2 (P019, P020), U=2 (P018, P021); 13 unilateral. P028/P029/P030 = thesis #15/16/17.
  **P024 was imaged after a partial right temporal resection** (report results with and without it).
  Invasively supported side: P016 (stereo-EEG), P017, P023, P025 (resection + histology), P026 (biopsy).
- **Controls:** 180 healthy adults (90 F / 90 M per thesis) from HCP Aging/Development, 3 sex-pooled bands
  of 60: `FM_20_39`, `FM_40_59`, `FM_60_79`. FM_20_39 = 30 HCD (≤21 y) + 30 HCA (≥36 y): **no control aged
  22–35**. Controls were scanned at HCP sites, not locally. Old per-sex dirs (`20_29F`, `F_*`, `M_*`) do not exist.
- **Pipeline B runs in symmetric space** (`--sym`): every subject registered (FSL flirt + fnirt) to a
  flip-symmetric T1 template. Calibration: GM %|zAI|≥1.96 = **12.6%** (was 31.5% in plain MNI; 12.9% before the 2026-10-20 validity-rule rerun); controls
  leave-one-out 6.9%. Original-space outputs archived in `_archived_origspace_zai_20260622/`.
- **zAI maps are antisymmetric → every cluster is a mirrored pair.** Count and vote with one member per
  pair (`cluster_hemi == ez_side_pred`). Pair counts (clusters at |zAI| ≥ 1.96, ≥ 50 vox; verified 2026-11-03): cohort
  698 hypo / 562 hyper / 3883 subtle / 2 mixed, median 313 pairs per patient (128–399); research tier (peak ≥ 3): 688 / 442 /
  3421 / 2, median 275 (90–373). P015 107 hyper / 6 hypo; P027 151 hypo / 2 hyper. The per-patient volumes in the manuscript
  (tab:perpatient, P029 10.4 vs 2.9 cm³) are 1.96-cluster volumes, not research-tier ones. Older numbers (229/14,
  7785/1406/1180/3, 698/556/3915/1) are double counts or stale.
- **Headline results (honest, after the 2026-10-20 validity-rule rerun):**
  - Regional (Pipeline A) best AUC 0.60 (95% CI 0.28–0.90); leave-one-out 8/13 = always-left baseline.
  - Voxel-wise primary rule (clinical tier): 7/13 agree (P013, P016, P017, P023, P024, P026, P029), balanced
    accuracy 0.55; no rule >8/13 or balanced accuracy >0.61; always-left 8/13, 0.50. Peak zAI 5.9–9.2 (no clipping).
  - Direction class tracks the global CBF offset vs the HCP band (ρ≈0.87): hyper-dominant P015/P029/P030 = artefact.
  - Chalfont (93 unilateral, 66 same-scanner controls), old ASL->T1 matrices (manuscript/deck): primary rule 58/93 (0.63) but 56 % of LOO controls get a
    strong/moderate call; regional normative temporal z 61/93 (0.65, AUC 0.69), calibrated calls 12/13 at 6 % FP.
    After the 2026-11-18 step-1 re-estimation (BBR; the later polish was rejected): rule 49/93 (0.53), 67 % of controls called; regional z 60/93 (AUC 0.68), cal. 12/14 (see the step-1 entry).
  - Voxel noise budget: control SD of AI 55–70 % at 0.8 mm → |zAI|=4 needs >200 % asymmetry (docs/audit/).
  - Protocol check (2026-11-03, Winston note: #1 region LI, #2 voxel AI, #3 CBF z vs controls, #4 z of AI): all four exist; #3 was only
    used for the direction class until `scripts/audit/perfusion_z_lateralization.py` (→ `ez_analysis_mdt/perfz/`). #3 hypo-volume side:
    Chalfont 59/93 (bal. 0.63), calibrated 11/13 at 6 % control FP; in-house 6–10/13 (in-sample sign rules, CI 0.50–0.92). Lobe-level
    localization on the true side is below the always-temporal baseline for every method (Chalfont: #4 28/72, #3 35/72, regional 18/72 vs 49/72;
    in-house 1–2/13): the largest abnormality lands frontal. Deviations from the note: Chalfont uses a fixed template atlas (no FreeSurfer);
    the symmetric template is study-specific, not MNI-sym.
- **Manuscript (private, `manuscript/`, gitignored):** targets *Clinical Neurophysiology* (prototype:
  Scarabello et al. 2026, Clin Neurophysiol 191:2112368). Title (changed 2026-12-09, user decision): "Normative regional and voxel-wise arterial spin
  labeling asymmetry for lateralizing the epileptogenic zone in drug-resistant focal epilepsy". Synced to
  Overleaf project 67201298ee1769ba89e90bad (upload via the file-tree Upload dialog; check the editor
  content hash after upload). Build: `conda run -n tex tectonic manuscript/Manuscript_Complete.tex`
  (tables on float pages at the end). Supplement: `manuscript/Supplementary_Material.tex`
  (+ `references_supp.bib`). Bibliography is PubMed-verified (`scripts/build_references_bib.py`, private);
  never add a reference without a PMID/DOI check. Old NeuroImage:Clinical version in `manuscript/_archive/`.
  Ethics: Queen's HSREB DMED-2472-21. Funding: SEAMO SEA-24-011.
  Open (authors): co-author approval of CRediT roles; name of the person who assigned MDT certainty grades.
- **Manuscript state (2026-11-04, journal limits met):** 4,987 words of main-text prose (`ms/wc.py` counter), 5 tables + 5 figures, 50 references
  (glass1976primary dropped, patenaude2011first added, PMID 21352927), 36 pages, no undefined refs. The supplement lives INSIDE
  `manuscript/Manuscript_Complete.tex` after the reference list (there is no Supplementary_Material.tex). Added 2026-11-04: Methods (iii)
  structural prior + pointer sentences; Results paragraph on the uncorrected-flow map, FIRST volume prior, sequential rule 68/93, cluster-size
  null 17/20, nested LOO, PVC, index forms; six new rows in `tab:enhanced` (Pareto marks moved to the sequential rule and the calibrated
  post hoc calls); Discussion/Limitations/Conclusions sentences; new supplementary sections `sec:provenance`, `sec:registration_supp`,
  `sec:indexform` (tab:indexform), `sec:flow_prior` (tab:flowprior, tab:improvements, tab:league) placed before the workflow section;
  the 2023–2026 literature paragraph, the thesis-rule sentence, the localization details and the reader's LI scale (now in the
  tab:reading caption) moved out of the main text to stay under 5,000 words. Build: `conda run -n tex tectonic manuscript/Manuscript_Complete.tex`.
- **Manuscript state (2026-11-03, superseded):** 4,994 words of main-text prose (counter `ms/wc.py` in the
  2026-11-03 session scratchpad: floats/captions excluded, `\%` handled), 5 tables + 5 figures in the article, 50 references
  (all cited), reference list at the end of the article, supplement after it (S1–S14). Fig. 5 is now the sensitivity/specificity/
  localization figure (`fig5_sens_spec`, `scripts/make_manuscript_figures.py::fig5_sens_spec`); the external-cohort schematic
  moved to the supplement (`fig5_external_cohort` → Fig. S4). Content added 2026-11-03: analysis-plan paragraph (#1–#4, two
  deviations), `sec:perfz` / `sec:perfz_results` (analysis 3, lobe localization), analysis-3 rows in `tab:enhanced`, detection-AUC
  sentence + thesis-rule result in Results, 2023–2026 literature paragraph in Discussion (5 new verified refs: zhang2025cbm,
  kershaw2025zai, jin2023harmonization, ndagijimana2026hippocampal, ripart2025aidhs; dropped pustina2015, marquand2016,
  huber1981, leys2013, worsley1996 + 9 earlier), supplement sections S8 alternative rules, S9 pipelines vs visual, S10 multivariate
  + methods table, S11 per-patient table, S12 strategies tested, S13 workflow/pseudocode (Algorithm S6), S14 case montages.
  Abstract 250 words incl. labels, 3 highlights ≤ 130 chars. Build: `conda run -n tex tectonic manuscript/Manuscript_Complete.tex`
  → 32 pages, no undefined refs. **Overleaf:** the user copies files there (own instruction 2026-11-03); the Overleaf copy had
  drifted (see memory), so copy local → Overleaf only.
- **Audit 2026-11-03 (thesis, sensitivity/specificity, literature):** `docs/audit/METHODS_AUDIT_2026-10-20.md` §10–12 +
  `docs/audit/LITERATURE_ASYMMETRY_METHODS_2023_2026.md` (70 PubMed-verified records). Scripts: `scripts/audit/thesis_roi_rule.py`
  (|AI| ≥ 10 rule: flags 35 % of Chalfont and 73 % of HCP controls), `scripts/audit/sens_spec_operating_points.py` (detection AUC
  0.45–0.55 on Chalfont for every statistic → no threshold with sens and spec both > 0.5; at spec 0.80 sens 0.19–0.25),
  `scripts/audit/strategies_2023_2026.py` (per-side Youden cut-offs collapse to always calling; PASCOM-style peak-cluster rule calls
  88/93 patients and 92 % of controls), `scripts/audit/best_operating_points.py` (combined/consensus statistics and the MNI-space
  hippocampal/amygdalar volume AI: best balanced point max_t min(sens, spec) 0.40–0.54 everywhere; **no method on today's
  images reaches sens and spec both ≥ 0.6**; §13 lists what would: peri-ictal timing, PVC/ATT-corrected GM CBF, native-space
  volumes, outcome labels, surface z-maps). Native-space structural prior on Chalfont (`scripts/audit/first_volume_ai.sh` = FSL FIRST
  on 170 staged T1s, 84 s each, `scripts/audit/volume_ai_chalfont.py` → `ez_analysis_mdt/audit/first_chalfont/`): hippocampal volume
  AI detection AUC 0.70, sign 62/93 (HS 16/18, MRI-negative 24/42), calibrated 24/31 at 6 % FP, Ndagijimana cut-offs 32/41; adding
  perfusion (sequential / two-feature LOO logistic) gives 64/93, HS unchanged; best balanced point 0.52 → requirement still unmet.
  In-house anatomy is MNI-space, so `first_volume_ai_inhouse.sh` must not be run (volumes normalized). Outputs under `ez_analysis_mdt/audit/`. Deck slides 31–34 carry these (43 slides).
- **Misdetected cases (2026-11-09, `interactive_viewer.py --misses`, options 26-27):** every method's call per patient
  against the reference, with the label file, each clinical source's side and the reasons. Tables
  `ez_analysis_mdt/misdetected/<dataset>/`, figures + case panels + `REPORT.md` in `visual_analysis/misdetected/<dataset>/`
  (gitignored); hand-coded in-house source sides and the thesis's own readings (thesis Tables 11-14, manuscript Table 1)
  in private `Dataset/reference_sources.csv`. Reproduces every published count. Chalfont: wrong calls inside the
  leave-one-out control range (|stat| < control 95th pct.) = rule 30/30, regional z 31/32, Flow 26/28, voxel mass
  34/34, #3 34/34, hippocampal volume 25/31 (24/31 after the 2026-12-09 control-set fix); calls beyond it: regional z 12/13 right, Flow 14/16, voxel mass 8/8
  (inside: 60-66 %); rule Moderate/Strong in 56 % of LOO controls; sequential rule 12/12 resected vs 31/47
  clinical-hypothesis labels; PET agrees with the methods against the label in N019 and N034. In-house rule misses
  (P015, P022, P025, P027, P028, P030) are all carried by subtle-class clusters; groups: the rule's own vote while
  others are right (P022, P025 parietal, P028 tie, P030), perfusion against the label (P027, all methods + thesis
  reader left, unchanged without the offset), global offset (P015). Offset test as the field normalizes (Boscolo
  Galazzo 2015 divides CBF by the GM mean; here the median GM #3 z is removed from both sides of every cluster and the
  rule re-run): in-house 8/13 vs 7 (P015, P025 reverse to correct, P028 tie -> R, P023 breaks), Chalfont 56/93 vs 58
  (8 misses fixed, 10 hits broken; after BBR 54/93 vs 49: 11 fixed, 6 broken) -- explains single misses, not a fix (Borghammer 2008 normalization bias).
  Extreme-only test (normative models count only |z| > 2 deviations, Rutherford 2022 eLife): rule with the subtle
  class dropped = 4/13 in-house (7 as run), 48/93 Chalfont (58; after BBR 44/93 from 49): hits rest on sub-threshold clusters as much as misses.
  Reason flags are threshold-free tests (offset removed / extreme-only call changes; hyper vs hypo volume).
  Source coding verified: 149/149 codes backed by a verbatim quote found in the patient's row of thesis Tables 11-14
  (private `Dataset/reference_sources_quotes.csv`, `verify_inhouse_sources()`, test), 17/17 tiers match manuscript
  Table 1; user decision 2026-11-09: tentative findings ('?') count as weak support for that side. The thesis's readings were graded beside the presumed EZ (blinding not stated): visual 9/13, ROI
  9/13, voxel 7/13 vs blind 5-9/13; they miss P017 and P027 like our regional methods. P023's regional LI score equals
  the fitted 05_ cut (called R only by strict inequality). Deck slides 52-59 (65 slides; 59 = bilateral / unclear patients); supplement S14
  (`sec:misdetected`, tab:misdetected_inhouse / _external, figS_misdetected_*), 39 pages.
  **Bilateral / unclear patients, kept apart (2026-11-18, user goal):** `MissAnalysis.bilateral_unclear()` ->
  `bilateral_unclear.csv` / `.png`, REPORT section 9 (never scored; manuscript untouched by design). In-house P018 /
  P019 / P020 / P021: blind methods all R in P019 (stereo-EEG 19 R vs 15 L), split in the other three; 11/12
  statistics with controls inside the control range (unilateral 35/39), calibrated regional z calls a side only in
  P020 -- the cancellation a bilateral EZ predicts. Chalfont `R_patients.csv` also carries B-labelled patients
  (N028, N059, ...), reported the same way. Test `test_bilateral_unclear_kept_apart`.
- **Chalfont step 1 (ASL -> T1) audit and fix (2026-11-18, user goal "images not aligned"):** `bet -f 0.3` on the PD
  reference kept the whole head (bright scalp fat), so the rigid fit was head-to-brain normmi. Audit of 170 subjects
  (header geometry vs saved matrix; CBF-cortex correlation and ventricle/cortex CBF in T1 space): saved fit better
  than headers in 162/169, worse in none, but BBR on the GIF white matter improved every weak subject (D042 8.7 deg
  off). `reg_chalfont_subject.sh` step a = whole-head normmi init (`_asl2t1_init.mat`) + `flirt -cost bbr` (labels
  81-94, global_abs), accepted only within 15 deg / 8 mm of the init and with a CBF-cortex correlation not lower
  (`chalfont_io.py step1pick`; N052's BBR slid 14 mm and halved the correlation -> rejected); `<ID> step1` mode and
  `run_registration.sh --redo-step1` redo a) + d) only. Re-estimated 2026-11-18 for all 170: correlation median
  0.41 -> 0.45, better (> 0.02) in 86 of 169, worse in none, median move 1.3 deg / 1.2 mm, largest C061 9.7 deg, D042 8.7 deg (`visual_analysis/registration_audit/step1_population.png`).
  Weighted-normmi search is unstable (D042 60 deg off): do not use. `make_qc.py` adds `asl_t1_method/gm_corr/vent_ratio` (+ flag `low_asl_t1_fit` < 0.20) and shows masked CBF.
  The dragged rim at the brain edge is trilinear resampling of 4-mm slices 15-40 deg oblique to the T1 (maps are zero
  outside the head natively; synthetic perfect alignment gives vent/cortex ~0.2 vs 0.35 measured); step 4 composition
  verified (rigid-then-warp r = 0.995). Viewer option 6 now shows spline CBF masked to the T1 brain + 2 mm, with native
  voxels, PD and mask as hidden layers, cached per matrix mtime. Old matrices: `external_chalfont/qc/asl2t1_v1/`;
  comparison `qc/asl2t1_v1_vs_v2.csv`; deck slides 13-15 (65 slides); Chalfont results slides 38-65 carry the final (BBR) numbers. Re-run of the whole Chalfont chain on the BBR matrices (2026-11-18 evening; repeated 2026-11-19 after the polish was rejected, results identical to the value): `run_chalfont_pipeline.sh both all` under run_capped (4 jobs, 52 GB; with 5 jobs the 03_ step of N015/N027 was OOM-killed), v2 features rebuilt (`prep_subject_features.py` skips existing npz, so stale features must be deleted and the base pass run before `--tissue`), #3, FIRST, PVC, multivariate, audits, misdetected report. **Final numbers (BBR):** pre-specified voxel rule 58/93 (0.62) -> **49/93 (0.53; baseline 0.54, p = 0.62)**, Strong/Moderate/Weak 18/21, 18/39, 13/28, LOO controls with a Strong/Moderate call 37/66 -> **44/66 (67 %)**; 19 of 93 calls flipped, mostly near-ties; median hemispheric cluster-volume asymmetry 0.68 -> 0.55 log units (part of the old asymmetry was registration). Flow-map rule 56/93, controls 42/66. Regional z temporal sign 61 -> 60/93 (cal. 12/14, AUC 0.68); Flow 65 -> 64/93 (cal. 14/16); nested LOO 54 TC / 64 Flow; voxel mass 59 -> 57/93; #3 hypo-voxels 59 -> 55/93; FIRST unchanged 62/93, sequential 68 -> 67/93; cluster null (t = 2) 14/18; best balanced point 0.41-0.55 (0.55 = Flow two-feature logistic, `first_chalfont/results_flow.csv`; 0.52 = FIRST volume alone). Manuscript (Methods step (a) = whole-head normmi init + BBR, greve2009bbr, PubMed 19573611; 51 references, 4,911 words, 39 pages) and deck (slides 13-15, 38-65) carry these numbers; pre-edit tex/pptx copies exist only in the session scratchpad.
  **Step-1 polish tried and rejected (2026-11-19):** an optimum check (+-1 deg / +-1 mm nudges, `external_chalfont/qc/asl2t1_optimum.csv`) suggested a +1 mm slice-direction residual in 54/169, and a bounded coordinate descent on the CBF-cortex correlation (`chalfont_io.py step1polish`, now audit-only) moved 80 matrices (median 0.6 deg / 1.1 mm) and was run through the whole chain once. A viewer check of N052/D010 then showed more CBF in the ventricles; on checks the polish does not optimise (CBF in a 1-3 mm shell outside the T1 brain, CBF in the lateral ventricles, both / cortex) it made 42/80 and 61/80 subjects worse (3 and 8 better), while only the gray/white contrast, which tracks its own objective, improved (77/80): it overfits its metric. BBR vs the original matrices passes the same checks (shell better 119/169, worse 7; ventricles 49/49). The polished matrices are in `external_chalfont/qc/asl2t1_polish_rejected/` (with README); checks in `qc/asl2t1_polish_independent_check.csv` and `qc/asl2t1_bbr_independent_check.csv`. The BBR matrices were restored and the chain re-run (2026-11-19 evening). Lesson: never accept a registration refinement on the metric it optimises; score it on an independent one (CBF outside the brain, ventricles).
  **Deliverables audit (2026-11-26):** two independent read-only audits of the manuscript and the deck against the outputs found stale secondary values the BBR update had missed; all fixed and re-verified: offset-removed rule 54/93 (11 misses fixed, 6 hits lost) and extreme-only 44/93, noise budget Chalfont 17-18 % / 34-37 %, mirror-Dice exclusion 61/89 and 57/89, LR+ 6.0 / kappa 0.71, lobe-size normalised localization 27/72 (now `perfusion_z_lateralization.py::lobe_fraction_localization`), the 16/72 lobe bar = multivariate model (not the regional statistic), Fig. S4 numbers read from the outputs, Fig. S2 regenerated (`figS2_chalfont_cases`), deck slides 7, 10, 16, 22-24, 37-49, 57, 62 and speaker notes. Lesson: after a re-run, audit every deliverable (incl. notes and figures with hard-coded numbers) against the outputs.
- **Region-level reference, hypo/hyper at the lesion, label check (2026-12-02, three user goals):**
  `scripts/audit/perfusion_z_lateralization.py --dataset chalfont|inhouse --lesions` (outputs in `ez_analysis_mdt/perfz/<dataset>/`).
  **What exists to verify a named region:** in-house = text only (thesis Tables 11/14 via private `Dataset/reference_sources.csv`): a structure is
  named in 11 of 13 unilateral patients, no lesion mask / electrode coordinates / post-op image (`inhouse_region_reference()`, `REGION_WORDS` ->
  `region_reference.csv`: 21 region pairs, label side lower 13, beyond controls 3, named structure = most asymmetric of 37 in 2/11 = the two
  tumours P025, P026, both hypo). Chalfont = `ez_lobe` for 72 + **hand-drawn lesion masks** in
  `/home/amin/multimodal/chalfont/data14/gavin/data.lesion.masks/{new.masks/update, flair.t1.with.olivia, flair.t1.updated}/<ID>_Lesion.nii.gz`
  (80 subjects, 46 of the 93 analysed, native staged-T1 grid; latest correction taken first), warped with the subject's fnirt warp to
  `external_chalfont/lesions_sym/` (`warp_lesions()`); 47 MRI-negative patients have nothing beyond lobe text.
  **Results (44 masks on the label side; every number against the same mask on the 66 LOO controls):** lesion CBF lower than its mirror 37/44
  (sign p = 5e-6), beyond the control range hypo 10 / hyper 1 (D019, FCD); HS 20/22 lower, tumours 7/9 lower and 0/9 hyper; the pipeline's
  |median z| >= 2 test fires at 0/44 lesions (43 subtle, 1 mixed). Flagged share of the lesion above the control 95th pct. 19/44 (cavernoma 4/4,
  gliosis 3/3, FCD 3/5, HS 8/22, tumour 1/9); largest cluster pair at the lesion (+8 mm) 19/44 vs 18 % in controls, top-3 25/44 vs 34 %; any
  cluster inside the lesion 42/44 but 79 % of controls; report's largest cluster names a lesion region 7/44, 3 most-flagged regions 12/44 (#4),
  18/44 (#3), always hippocampus 26/44; lobe 15/44 vs always temporal 33/44. All 93: hyper-dominant maps 31 -> rule right 10/31 (label-side
  temporal lobe actually lower in 19/31, offset +0.77 SD) vs hypo-dominant 39/62 (-0.67 SD); existing rule table: assume-hypo `flip` 54/93,
  hyper-only 15/31 -> the hyper class is mostly the offset, keep it as a descriptor, do not let it choose the side.
  **Do results change (goal 3):** no headline number. **D062** is labelled R (`side_column`) but the mask, the recruitment log ("Left hippocampal
  atrophy and sclerosis") and FIRST volumes (L 1759 vs R 2755 mm3) are left and all 10 methods call left. **Handled as a sensitivity analysis,
  not a label edit** (the reference was fixed before the analysis; `subjects.csv` untouched): `label_sensitivity()` re-scores the label-free calls
  -> `ez_analysis_mdt/perfz/chalfont/label_sensitivity.csv`, manuscript Table S12 (`tab:label_sensitivity`), deck slide 48: every method +1
  correct (rule 50, regional z 61, cal. 13/14, Flow 65, FIRST 63, sequential 68; 44 L / 49 R), balanced accuracy +0.008 to +0.013, AUC -0.001 to
  +0.022, no conclusion moves; label-fitted statistics (nested LOO, logistic, Youden) not re-estimated. If the clinical team confirms left, change
  `LABEL_REVIEW` into a real override in `build_subjects.py`, re-run the Chalfont chain and audit every deliverable. D035 = left HS + right occipital damage (mask is the occipital lesion); D016/D023/D036 log-text conflicts checked, label holds.
  Deliverables: figure `scripts/make_manuscript_figures.py::figS_lesion_reference` (+ deck crops in `visual_analysis/lesion_reference/`);
  deck **72 slides**: 36-37 "Hypo or hyper (1/2, 2/2)" after the direction-rule slide, 46-47 "Region reference (1/2, 2/2)", 48-49
  "Region-level localization (1/2, 2/2)", 50 "Do the results change?" after the localization audit (later slides +2 / +7; builder in the session scratchpad drops and re-adds by title, and
  must call `rename_slide_parts` after a drop or part names collide); manuscript: Methods pointer in `sec:perfz`, one Results sentence,
  Discussion direction sentence and Limitations phrase rewritten, supplement `sec:lesion_reference` (tab:lesion_reference,
  fig:lesion_reference, tab:region_localization = Table S15, fig:region_localization) + a label-check paragraph and Table S12 in `sec:provenance`; 42 pages, main text ~4,995 words (4,911 + 84 by a re-implemented
  counter; the original `ms/wc.py` is gone). Viewer: all-layers view outlines the drawn lesion (green) for the 46 Chalfont patients. Tests
  `test_lesion_direction_rule_matches_pipeline_and_pathology_classes`, `test_lesion_reference_counts_and_label_conflicts`, `test_label_sensitivity_keeps_the_recorded_reference`. Caveats: post hoc;
  lesional patients only; low-grade tumours only; atrophy / signal void lowers CBF inside a mask irrespective of perfusion.
- **Region-level localization (2026-12-02, user goal "region level, not only lobe level"):** `scripts/audit/perfusion_z_lateralization.py --dataset
  chalfont|inhouse --regions [--reuse]` (`region_localization()`; outputs in `ez_analysis_mdt/perfz/<dataset>/`: `region_localization.csv` summary,
  `region_localization_hits.csv`, `region_localization_per_patient.csv` = the top-3 regions of every analysis for EVERY unilateral patient,
  `region_features.csv` cache; run the Chalfont pass under run_capped, ~7 min). Unit = the 37 region pairs. **Reference region:** regions covering
  >= 10 % of a drawn lesion (44 Chalfont) or the structure named in the record (`REGION_SETS` words; Chalfont 20 from the SEEG workbook
  'Localisation' column + recruitment log, 6 tentative = every naming statement carries a '?'; in-house 11 from thesis Tables 11/14, gliosis /
  white-matter hyperintensities excluded as incidental). Lobe words name no region -> 29 Chalfont and 2 in-house (P022, P028) patients cannot be
  scored at region level; D062 (label under review) is not scored. **Rankings:** report's largest clusters; #4 share of |zAI| >= 1.96; #3 share of
  z <= -2 on the reference side; both also as z against controls (Chalfont only: no in-house control zAI maps); regional z_LI (|z| and towards the
  reference side). Hit = a reference region in the top 1 / top 3; null = each of the 66 controls ranked the same way against the other 65 (or chance
  from the reference-set size, 5 % / 16 %). **Results, Chalfont n = 64:** top 1 9-12, top 3 13-24 (best #3 share 24/64; controls 11-16 %; p <= 0.005
  for the share rankings and signed z_LI, report 16/64 p = 0.04 vs chance, unsigned z_LI p = 0.06), median rank of the reference region 5-8 of 37;
  **always 'hippocampus' 33/64**. Reference outside the hippocampus (n = 31, prior scores 0): top 3 up to 14/31 (#3 vs controls; controls 17 %),
  top 1 up to 9/31 (z_LI); hippocampal references (n = 33): top 3 at most 12/33. In-house n = 11: top 1 = 2 for every ranking except #4 share (1),
  always P025 / P026 (the tumours); always hippocampus 7/11. Reading: region-level localization is above the control rate but right in a minority,
  and adds information only for extra-hippocampal lesions. Figure `make_manuscript_figures.py::figS_region_localization`; deck slide 48;
  manuscript: Methods pointer + one Results sentence + Limitations phrase, supplement paragraphs in `sec:lesion_reference`, Table S15. Tests
  `test_region_words_name_regions_and_lobe_words_do_not`, `test_region_level_localization_counts`.
- **Region-level localization: failure analysis and calibrated ranking (2026-12-02, user goal "why localization does not match the labels; fix it
  for seizure, tumour, hypo/hyper"):** `region_localization()` in `scripts/audit/perfusion_z_lateralization.py` (`--regions`). **Causes**
  (`region_localization_diagnosis.csv`, `_control_first.csv`): (1) the thalamus, in no reference, outranked the reference region in 22/64 external
  and 7/11 in-house patients but is first in only 5/132 control rankings = remote thalamic effect (choi2003thalamic, PMID 12557048, added to
  references.bib); (2) Gaussian z of a thresholded share over-rewards small regions (transverse temporal first in 14 % of control rankings);
  (3) signal ceiling: reference region beyond the control 95th pct in 17/64 (in-house 3/11), tumours within the control range at the lesion 8/9.
  **Fixes, chosen on the 44 drawn lesions (development), tested on the 20 record references (held out) + 11 in-house:** `hypo_pct` = empirical
  control percentile of the hypoperfused share, thalamus not a candidate (control-first max 6 %); `hypo_pct_atrophy` = FIRST hippocampus/amygdala
  volume asymmetry beyond the control 95th pct on the reference side ranked first (external only); `hypohyper_pct` = larger of hypo and hyper
  percentiles (tested, worse). **Results (top 3 / top 1):** all 64: share3 24 -> hypo_pct 33/15 -> +atrophy 39/28 (always hippocampus 33/33);
  development 18 -> 23 -> 30; held-out 6-7 -> 10/20 (controls 21 %, p = 0.003), +atrophy 9/20; hypo-or-hyper 25/64. By pathology (top 3): HS 7 ->
  13 -> 21/24, MRI-negative 5 -> 8/15, gliosis 4/4, tumours 3/9 throughout (normal perfusion), FCD 3/7, cavernoma 2/4; the one hyper lesion (D019)
  ranked first by every calibrated version. In-house unchanged 2/11 (HCP controls from another scanner; no native volumes) -- in-house control
  shares are now computed (LOO perfusion z from the band accumulators; no control zAI maps, so no #4 control rate). Per patient:
  `region_localization_per_patient.csv` (`hypo_pct_detail`: each named region with hypo/hyper and control percentile). **Platform:** viewer option
  22 (regional normative) now prints the calibrated region ranking (`region_localization_lines()`); option numbers unchanged. Manuscript: Results
  sentence, supplement paragraph + Table S15 (development / held-out / in-house columns, 11 rankings), Fig. S region localization (green =
  calibrated); deck 72 slides: 48 "Region-level localization (1/2): why it missed the labels", 49 "(2/2): after the fixes", 50 "Do the results
  change?" (region line updated). Main text 4,949 by the re-implemented counter (~4,987 on the original scale). Tests
  `test_calibrated_region_ranking_fixes_and_holds_out` (+ updated `test_region_level_localization_counts`).
  **Round 3 (tumours), tested and NOT adopted:** regional T1 mean / 10th-pct / LI deviation and focal T1 (99th pct of a voxel-wise |z| of
  brain-median-normalized, 1.5-voxel-smoothed 2-mm T1 vs the 66 controls), alone or averaged with perfusion: development 15-22/44, held-out
  1-8/20, tumours 3-4/9 (prototypes + results in the session scratchpad `loc/`, not in the repo). Tumours remain the data's limit.
  **Platform:** features now cover every patient with maps (17 in-house, 99 Chalfont, bilateral/unclear included) and
  `region_ranking_report.csv` gives the label-free top-3 regions on BOTH sides (hypo/hyper/atrophy, control percentile);
  `06_clinical_interpretation.py::_region_ranking()` adds a "WHERE (calibrated region ranking)" block to every surgeon report
  (txt + json key `region_ranking`; reports regenerated 2026-12-02 for both cohorts, cohort_concordance.csv byte-identical). Test
  `test_clinical_report_carries_label_free_region_ranking`; 103 pass.
  **Round 4 (in-house), not adopted:** MNI-space aseg atrophy (`ez_analysis_mdt/perfz/inhouse/aseg_volume_ai_mni.csv`; normalization hides
  P017's known left atrophy, only P024's cavity is extreme) and a site-matched reference (other 16 in-house patients): both 2/11, the tumours
  P025/P026. Remaining limits are in the data (METHODS_AUDIT s. 18, last paragraph).
  **Round 5, Flow map** (`--regions --flow` -> `ez_analysis_mdt/perfz/chalfont_flow/`): worse than TC for localization (calibrated 26 vs 33/64, held-out 7 vs 10/20); not adopted.
- **Where in the brain (2026-12-07, user goal: localization explained for clinicians/surgeons):** `perfusion_z_lateralization.py --dataset <c> --atlas`
  (`region_atlas()`) -> `ez_analysis_mdt/perfz/<c>/region_atlas.csv`: per region pair and side, hypoperfused share (#3 z <= -2) beyond the
  band's control 95th pct (controls LOO, rate ~6 %), patients aligned to the EZ side, exact McNemar ipsi vs contra, strata, drawn-lesion counts.
  External (93): ipsi > contra insula 21.5/9.7 (p 0.003), hippocampus 19.4/8.6 (0.013), entorhinal 19.4/9.7 (0.02), med. orbitofrontal 12.9/5.4
  (0.04), temporal pole trend; HS: hippocampus 28/4; MRI-negative: rostral ACC 23/9, mOFC 17/4; bilateral (no side): thalamus 19/15,
  paracentral 24/19, precentral; amygdala not lateralizing; hyper mostly contralateral (mirror); none survives FDR (exploratory). In-house
  13: nothing significant, flagged 3.4x control rate both sides (site). Mechanisms + 10 PubMed-verified refs (lim2008pasl, henry1990interictal,
  wong2010extratemporal, chassoux2004metabolic, feeney1986diaschisis, grade2015asl, macintosh2010arrival, asllani2008pvc,
  knowlton2001hippocampal, rowe1991postictal; alsop2015recommended got its PMID note). Manuscript: Results + Discussion sentence (4 new
  main-text refs; main text cites 40), supplement `sec:region_atlas` (Table tab:region_atlas, Fig fig:region_atlas =
  `make_manuscript_figures.py::figS_region_atlas`), viewer paragraph + `fig:viewer_captures` (`figS_viewer_captures`, real FSLeyes windows
  P016/D030 options 13/16/22) in `sec:workflow`; main text 4,960 (scratchpad counter; trimmed redundant numbers); `-{}-` in \texttt; three
  oversized floats shrunk. Deck 109 slides: 50-52 'Where in the brain (1/3)-(3/3)' after region-level localization (builder
  `add_where_slides.py` + `where_cites.json` in the session scratchpad); later slides +3 (Methods by cohort now 59-61, viewer tour 79-109).
- **Methods by cohort (2026-12-07, user goal: which methods work on which cohort and why):** `python scripts/v2/multimetric_comparison.py --cross`
  (`cross_cohort()`) -> `ez_analysis_mdt/v2/cross_cohort/{cohorts,methods}.csv`: every method's calls from `misdetected/<dataset>/cases.csv`,
  balanced accuracy (no call = not right) with patient bootstrap CI, exact one-sided binomial p vs the majority baseline, between-cohort
  difference (bootstrap CI), strata. **What each cohort can show:** in-house n = 13 needs 12/13 to beat the baseline (CI +-0.27), Chalfont 59/93
  (+-0.10). Voxel control SD of AI in 37-pair GM 57.5 % in-house (bands 53.0/57.5/64.4) vs 29.8 % Chalfont (same scanner), flagged GM patients /
  LOO controls 12.6/6.9 vs 9.4/6.1 %, median |global offset| 0.78 vs 0.74 SD (similar: the offset is not a cohort difference). **Results:** no
  method evaluable on both differs detectably (largest #3 +0.14, CI -0.14 to 0.43) except the calibrated regional call (12/14 vs 0/2 calls);
  above baseline only external: sequential 67/93 (0.72, p = 0.0002), Flow regional 64/93 (0.68), FIRST volume 62/93 (0.68), TC regional 60/93
  (0.64, p = 0.02); none in-house (unblinded readings 9/13 included). Clinical: FIRST 22/25 in HS but 28/47 MRI-negative; regional perfusion
  31/47 MRI-negative (p = 0.02) = the only signal above chance there; Flow 16/21 other lesions. Manuscript: one Discussion sentence
  (sec:method_comparison) + Supplementary Section S19 `sec:cross_cohort` (Tables S21 tab:cross_cohort_data, S22 tab:cross_cohort, Fig. S6
  fig:cross_cohort = `make_manuscript_figures.py::figS_cross_cohort`); main text 4,954 by the scratchpad counter (two sentences trimmed);
  all `\paragraph{X.}` headings lost their trailing period (the class adds one: 'X..' was printed). Deck slides 59-61 (were 56-58) 'Methods by cohort
  (1/3)-(3/3)' after the league table (builder `add_cross_cohort_slides.py` in the session scratchpad). Test `test_cross_cohort_method_comparison`.
- **Viewer tour appendix (2026-12-07, user goal: real terminal + FSLeyes images in the deck):** `python interactive_viewer.py --subject <ID> --tour [N ...]`
  (`run_tour()`) types every menu option into the real menu, runs FSLeyes on a nested Xephyr display (:7), grabs each window unmodified
  (`import -window`, once drawn and two grabs agree) and renders the terminal text (`render_terminal_png()`) -> `visual_analysis/viewer_tour/<ID>/`
  (NN_<option>.txt, _terminal.png, _fsleyes.png, index.tsv; a partial tour updates its rows). Samples P016 (in-house, R mesial TLE, stereo-EEG,
  rule R) and D030 (Chalfont, L HS + FCD, resected, rule Strong-L). Deck (now 109 slides): 79 = 'Viewer 0/30' (menu + how to run/capture), 77-106 =
  one slide per option (in-house left, Chalfont right; FSLeyes window or the PNG the option opens on top, terminal below). Builder in the session
  scratchpad (`add_viewer_tour_slides.py` + `tour_text.py`, drops titles starting 'Viewer'). Found and fixed on the way: option 28 (island
  cleaning) showed nothing for every patient since the consensus atlas was wired in (`clean_overlay.set_dataset` passed a set to np.isin ->
  empty mask; test `test_island_cleaning_fixed_atlas_mask_keeps_the_37_pairs`); option 22 printed the calibrated region ranking twice.
  Chalfont options 26-27 read the network share and can take > 15 min (NFS waits).
- **Deliverables audit (2026-12-07, finished 2026-12-08):** two read-only audits (manuscript completeness/tone; deck slides 36-58
  and 76-106) after the topography, by-cohort and viewer-tour additions; all findings applied and re-checked. Manuscript: 25 tone/consistency
  edits (abstract Conclusions no longer says "no localizing signal"; "no method differed between cohorts" qualified by the 12/14 vs 0/2
  calibrated regional calls, Fisher p = 0.05; region SD cut stated in AI units: ~6x in-house 58 -> 7-11 %, ~3x external 29.8 -> 9 %, never
  "tenfold"; thesis readings "made beside the presumed EZ", never "unblinded"; Gaxiola-Valdez 2017 = postictal HYPOperfusion, Rowe 1991 =
  postictal hyperperfusion; Fig. S2 caption gives D062's left evidence; in-house calibrated regional calls 1-2), American spelling throughout
  (31 replacements; bib keys/labels untouched), hippocampal-sclerosis counts explained (22 alone, 25 with dual pathology in the 93,
  24 of the 64 region-scored, 18 = recruitment grouping for the structural prior), label-sensitivity caption names its statistic.
  Build: 46 pages, no undefined refs, main text 4,961 by the scratchpad counter. Deck (109 slides): 17 number fixes (e.g. 66 controls =
  70 - 3 ASL QC - 1 duplicate C025; Chalfont voxel SD 30 % not 55-70 %; in-house largest-cluster temporal 2/13) + 30 wording edits.
  Not changed (judged consistent): the Discussion's "boundaries and noise" explains where the LARGEST cluster lands; the region atlas's
  insula/orbitofrontal network finding is about the ipsilateral EXCESS.
- **z first, then the asymmetry index (2026-12-09, deck slide 6 proposal z(v) = CBF z vs controls, AI = [z(v) - z(v~)]/[z(v) + z(v~)]):**
  `scripts/audit/ai_definitions.py` adds `zratio_raw/_gm` (literal) and `zabs_raw/_gm` ((z_L - z_R)/(|z_L| + |z_R|)) next to the existing `zdiff`
  (z_L - z_R, audit s.14); both cohorts re-run (earlier rows reproduce; `summary.csv` now keeps the other cohort's rows). Literal ratio: Chalfont
  regional 45-51/93 (below the majority 50), voxel 8 mm on CBF/GM 38-39/93, in-house 4-7/13; its sign disagrees with z_L - z_R in 43-59 % of
  patients and controls (z + z~ < 0 inverts it) -> not a valid index. z difference = the current method (61/63 vs 60/61). Native 0.8 mm
  (`voxel_noise_budget.py zfirst`, FM_40_59): control SD of z_L - z_R 1.26, z = 4 needs 227 % (GM) / 226 % (hippocampus) / 288 % (temporal) vs
  230 / 221 / 278 % for AI-then-z: the order of z-scoring does not change the noise budget. Audit s.19; test `test_z_first_asymmetry_forms`.
- **Z-first regional index = principal regional statistic (2026-12-09, user goals: fix the z-first proposal, make it the main technique in the
  manuscript and deck, clean formulas in the tables):** the literal ratio fails because z_L + z_R changes sign; the repair keeps the order (z of each
  side against the controls first) and uses control percentiles: `AI_z = (P_L - P_R)/(P_L + P_R)`, `P = Phi(z)`, then z against the controls' AI_z and
  the mean over the 37 pairs (`Z_all37`, manuscript symbol z-bar_AIz, Eq. 4 `eq:aiz`). Code: `scripts/v2/analyze_v2.py` (`side_vector`,
  `z_first_index`, `Z_*` beside the LI-first `R_*`), `scripts/audit/ai_definitions.py` (`zphi_*`, `selection()`, `paired()`),
  `scripts/audit/volume_ai_chalfont.py --stat Z_all37`, viewer methods `zfirst / zfirst_cal / zfirst_flow / sequential_zfirst` and option 22
  (`z_first_statistic()`). **Results:** external 65/93 (bal. acc. 0.70, AUC 0.71 (0.60-0.81), p = 0.001; L 28/43, R 37/50; MRI-negative 32/47),
  calibrated 12/14 (threshold 1.18; wrong D019, N019), Flow 64/93 (6/7), in-house 9/13 (calibrated 0/1); sequential volume -> z-first 67/93 (0.72),
  the same as volume -> Flow LI-first. vs LI-first temporal (60/93, 0.64, 12/14): 11 gained / 6 lost, McNemar p = 0.33; split-half selection among
  132 variants 0.60 held out (0.59 asymmetry-first) -> **post hoc, in-sample, gain within the selection margin; always report the LI-first statistic
  beside it and keep the pre-specified voxel rule (49/93) as the pre-specified result.** Literal ratio 45-46/93, |z| ratio 60/93 with <= 3 calibrated
  calls, z difference 61-63/93 (audit s.19.1 lists every variant). Manuscript: abstract/highlight, Methods `sec:enhanced` (i), Results, `tab:enhanced`
  rows, Fig. 4 (`fig4_enhanced(stat="Z_all37")`), Discussion/Limitations/Conclusions; supplement **Table S10 `tab:formulas` = every statistic with its
  formula and decision rule**, `sec:indexform` rewritten (Table S19, Figs S7 `figS_zfirst_forms`, S8 `figS_zfirst_steps`), league (S22), cross-cohort
  (S24, Fig. S9; seven methods above baseline, all external), misdetected and label-sensitivity tables (z-first 65 -> 66; its calibrated calls
  unchanged because D062 is not called). Supplementary numbering moved (+1 table from S10 on, cross-cohort figure S9): 49 pages, main text ~4,990 words (5,274 by the scratchpad counter), abstract 250.
  Deck **112 slides** (114 after the formula-table entry below): 6 notation (five formulas), new 7-8 "Formulas (1/2): the four planned analyses" / "(2/2): the post hoc estimators" (formula
  images, side call, agreement), 20-21 "Index form (1/2), (2/2)" (was one slide "The 200 is cosmetic..."), 44 "A z-first regional index does better",
  45 "The z-first regional index, step by step", updates on 9, 46-47, 56, 58, 60, 61 (league), 63-65, 67-69, 75, 81; later slides +3 (viewer tour
  82-112). Builder = session scratchpad `deck/{lib,build,part2}.py` (python-pptx, anchors on titles; formulas as matplotlib mathtext PNGs).
  Bilateral/unclear after the re-run: in-house 15 of 16 statistics inside the control range (unilateral 47 of 52), external 45 of 48; calibrated
  z-first calls N027 only. Tests `test_z_first_index_is_the_principal_regional_statistic`, `test_z_first_asymmetry_forms`,
  `test_regional_normative_equals_v2_table`, `test_bilateral_unclear_kept_apart`; 109 pass.
- **Formulas in the method tables + second deliverables audit (2026-12-09, user goal: clean formulas in the tables of the manuscript and the deck):**
  manuscript main Table 2 `tab:pipelineA` (now `table*`) has a Definition column for the nine aggregation scores (T = 11 temporal pairs, M = 4 mesial pairs of
  Pipeline A; the v2 estimators use T = 10, mesial = 2, stated where used); main Table 3 `tab:rules` (`table*`) defines every voxel-wise rule (V_s = sum of
  retained pair sizes per side, call at 1.05x, e(c) per rule, primary-rule grades); main Table 4 `tab:enhanced` caption gives the metric formulas (PPV, balanced
  accuracy, LR+, kappa) and symbols in the row labels; Table S3 `tab:thresholding_compare` has a Retention-rule column (M1-M13); Table S10 `tab:formulas` caption
  states the leave-one-out reference, the observed 4/66 call rate and the valid-pair mean; Table S22 `tab:league` has a "Statistic and call" column. Main tables:
  1 patients, 2 pipelineA, 3 rules, 4 enhanced, 5 reading. Deck **114 slides**: 7-10 = "Formulas (1/4)-(4/4)" (planned analyses, post hoc estimators, nine
  aggregation scores, voxel-wise rules + metrics); everything after slide 8 moved by +2 (Index form 22-23, Pipeline A 37, z-first 46-47, sens/spec 60, league 63,
  Methods by cohort 64-66, conclusions 83, viewer tour 84-114). Audit fixes applied to both: 12 (not 13) patients right in at most one method; inside-range
  agreement 56-67 %; selection optimism 0-6 patients applies to the LI-first candidates only (z-first: split-half 0.60); direct z ratio 45-46/93 for temporal /
  all-37 (mesial 51); AI vs LI max |dz| 3e-12 voxel; calibrated regional precision Fisher p = 0.05 (LI-first, 12/14 vs 0/2) and 0.20 (z-first, 12/14 vs 0/1);
  sequential CI 0.63-0.81; Fig. 5 (`fig5_sens_spec`) now plots the z-first index and reads the thesis-rule marker from the outputs (29 right / 11 wrong of 93,
  32 % of controls; was hard-coded 26/36, 35 %); `sens_spec_operating_points.py` scores `Z_all37` (detection AUC 0.57 external, 0.53 in-house; sens 0.19 at spec
  0.80); `volume_ai_chalfont.py` writes `lateralization_auc` for the sequential rule (statistic / its control threshold: 0.77 (0.67-0.86) Flow LI-first,
  0.76 (0.66-0.85) z-first; the earlier 0.78 was not reproducible). Manuscript 51 pages, 5,276 on the scratchpad counter (~4,992 words), abstract 249. User decisions 2026-12-09: the 55-70 % control SD
  is not quoted in the abstract or the highlights (it stays in Results and the noise-budget table); the three highlights state the methods (four normative analyses in two cohorts scored
  against control false-positive rates, the z-first index, its agreement in MRI-negative patients, 32 of 47), each <= 130 characters; the abstract's Results lead with what worked best and why (regional control-referenced index 65/93, with hippocampal volume first 67/93, threefold lower control SD after regional averaging; the in-house cohort appears only as 'without same-scanner controls, 13 patients could not separate the methods'), Conclusions = the two novelties (z-first regional index, sequential volume-then-index rule), why they beat voxel maps (regional averaging + same-scanner controls), weak localization, and the routes to improvement (higher SNR, multi-delay acquisition, outcome-defined reference sides); Significance = report regionally against same-scanner ranges, value in MRI-negative patients pending prospective validation; abstract 250 words; the 12 of 14 calibrated calls are likewise not quoted in the abstract or highlights, nor is the symmetric-registration result (31 % to 13 %; a routine processing step).
  **Independent formula audit (same day), all applied:** the supplement's thresholding definitions disagreed with `src/thresholding.py` and now follow the
  code (M1/M5 use the map re-standardized within the mask; M2 clusters >= 10, not 50; M3/M4 p-values against a half-normal noise scale within Q; M6 = clusters at
  the 85th percentile with a smoothness-based extent, not a p = 0.001 GRF test; M8 = three-component mixture, posterior > 0.5; Q = CBF of voxel and mirror
  > 10 % of the brain median); primary-rule grades as coded (strong ratio > 3; weak >= 1.05 or extratemporal only, unilateral or >= 2x; else bilateral);
  superscripts in tab:rules / tab:rules_external = no retained cluster pair, volumes within 5 % (<= 2 in-house, <= 7 external per cell) count as incorrect;
  cluster volume is W_s (V = hippocampal volume), mesial set of Pipeline A is T_m (LI_M = z-mass index); polarity flip = side with negative zAI; league
  cluster-null row = cluster call else sign of z-bar temporal (60/93; in-house 9/13, was 6/13 = another scope) and analysis-3 calibrated 13/10 = temporal
  mean z; CV-ratio AUC CI 0.28-0.95 (`per_index_discrimination.py` now writes `auc_ci_low/high`, same stratified bootstrap as the aggregation scores; 0.24-1.00
  was not reproducible); the "always majority" AUC is 0.50 (`multimetric_comparison.py` no longer lets it inherit the voxel rule's index; composite ranks of
  three rows moved by one); deck slide 35: M7 permutes |zAI| across voxels (not hemisphere sign flips). Lesson: a formula column must be transcribed from the
  code, not from the existing Methods prose, and audited against it.
- **Manuscript reframed around what worked (2026-12-09, user goal: "change your perspective"; negatives, weaknesses and routes to improvement go in the Results):**
  the paper now leads with the control-referenced (z-first) regional index and the sequential volume-then-index rule; the title is now "Normative regional and voxel-wise arterial spin labeling asymmetry for lateralizing the epileptogenic zone in drug-resistant focal epilepsy" (user decision; also in README and the deck title slide).
  **Results order:** 3.1 study population; 3.2 lateralization by the control-referenced regional index (`sec:chalfont_results`); 3.3 hippocampal volume and the
  sequential rule; 3.4 why regional, control-referenced statistics lateralize (`sec:noise`: noise budget + symmetric-registration calibration); 3.5 where the asymmetry
  lies (`sec:perfz_results`: region atlas, lesions, region ranking); 3.6 analyses that did not lateralize (`sec:direction_results`; paragraphs: regional indices without
  controls, voxel-wise rules, direction class, perfusion z-score, lobe-level localization); 3.7 weaknesses and routes to improvement (`sec:method_comparison` and
  `sec:limitations` both point here; paragraphs: selection, sensitivity and specificity, reference standard and samples, tested without gain, routes to improvement).
  There is **no separate Limitations section**; the Discussion (novelty and previous studies, topography and direction, clinical use, methodological implications) points
  to 3.7. Introduction's last paragraph states the two contributions; Methods heading `sec:enhanced` = "Control-referenced regional estimators and structural prior (post hoc)".
  **Float numbers changed:** Table 1 patients, **2 `tab:enhanced`, 3 `tab:pipelineA`, 4 `tab:rules`**, 5 reading (regional call row first); Fig. 1 overview,
  **2 `fig:enhanced` (z-first), 3 `fig:sensspec`, 4 `fig:calibration`, 5 `fig:cases`** (figure files keep their old names). Abstract (250 words) and highlights as
  recorded in the 2026-12-09 formula entry. Main text 4,893 on the scratchpad counter, 50 pages, no undefined refs. Every number in the moved text was taken from the
  previous version (pre-reframe copy only in the session scratchpad). Honesty rules kept in the new framing: "post hoc / in-sample" stays in Methods, 3.7 and
  Conclusions; the pre-specified rule (49/93) and the majority side (50/93) are stated; balanced accuracy accompanies every count.
  **Overview diagram (same day, user goal):** `fig1_schematic` now has a violet box under the regional pipeline, "Control-referenced regional index (z first)":
  z_s,i = (CBF_s,i - mu_s,i)/sigma_s,i, P = Phi(z), AI_z,i = (P_L - P_R)/(P_L + P_R), z-bar_AIz = mean over the 37 pairs of its z against controls, sign = side,
  call beyond 95 % of controls, sequential rule with hippocampal volume first (the literal z ratio of the original proposal is not drawn: invalid, see the z-first
  entry). Same change in: Fig. 1 caption, `figS_workflow` (v2 box + figure list), Algorithm `alg:regional` (z-first first, LI-first and sequential rule as steps),
  deck slide 5 ("Framework: one registration, two pipelines, a z-first index"; builder `part3.py` in the session scratchpad, which also renumbers the deck's
  manuscript Table / Fig. references), `README.md` (external table with the BBR numbers + a "Control-referenced regional index" section) and
  `docs/pipeline/01-overview.md` (diagram + cohort line).
  **Same formula in box B, voxel-wise (same day, user request):** box "B Voxel-wise pipeline" of `fig1_schematic` (figsize 7.2 x 5.8) now shows both orders:
  "as run" AI(v) -> z_AI(v) and "z first (8-mm maps)" z(v) = [CBF(v) - mu(v)]/sigma(v), P(v) = Phi(z(v)), AI_z(v) = [P(v) - P(v~)]/[P(v) + P(v~)], then z against the
  controls' AI_z. This is the existing `zphi_raw` voxel definition of `scripts/audit/ai_definitions.py` (hypoperfused z-mass at |z| >= 2, 37-pair scope): external
  59/93 (0.63) vs 57/93 (0.61) asymmetry first, 4 gained / 2 lost, exact McNemar p = 0.69 (now written to `paired.csv` by `selection()`), 1 calibrated call (correct),
  in-house 9 vs 8 of 13, Flow 57 vs 58 -> **at the voxel scale the order does not matter; the production pipeline (02_) keeps asymmetry-first zAI, and the diagram
  labels the z-first voxel form as the 8-mm variant, not as what the cluster rule uses.** Carried into: Fig. 1 caption, Methods `sec:enhanced` (ii) clause, one
  Results parenthesis ("59 with the z-first form per voxel"), Table S10 row "Z-first voxel-wise index", `sec:indexform` paragraph, Algorithm `alg:zmass` last step,
  `figS_workflow` audit box, README and overview doc, deck slides 5 (picture + step 4), 6 (notation item 4), 8 (takeaway) and 23 (item 5). Test
  `test_z_first_asymmetry_forms` asserts 59 / 57 / 9 and the 4-vs-2 pair. Manuscript 51 pages, 4,914 on the scratchpad counter, abstract 250.
  **Other diagrams and slides aligned (same day):** `fig5_external_cohort` (Fig. S1; deck slide 44) box B = "Control-referenced estimators (post hoc, both cohorts)"
  with the z-first chain, results box reads the z-first rows of `multimetric_comparison.csv`; deck slide 32 ("motivation for the control-referenced regional index"),
  37 (Pipeline A "To improve" card points to the z-first index), 44 (picture + bullet B), 83 "Conclusions and next steps" rewritten in the new framing (Index 65/93,
  0.70, MRI-negative 32/47; with structure 67/93; why; did not work; localization; no 55-70 % and no 12 of 14 as headline). The order of the deck's slides is unchanged.
  **Fig. 1 cleaned: z first only (same day, user request "old and new content are mixed; keep the new, remove the old"):** `fig1_schematic` (figsize 7.2 x 5.5)
  now draws inputs -> "Regional pipeline (z first)" (z_s,i, P, AI_z,i, z of AI_z, mean over 37 pairs) and "Voxel-wise pipeline (z first)" (8-mm maps: z(v), P(v),
  AI_z(v), z of AI_z, hypoperfused mass M_h, LI_M) -> one violet box "Side call, scored on controls" (sign, 95th percentile of LOO controls, sequential rule with
  hippocampal volume, external cohort) -> "Lateralization per patient" and "Direction and location" -> reference. Removed from the diagram: LI + 14 further indices,
  9 aggregation scores, AI(v) = 200..., z_AI, the cluster tiers, the per-cluster direction box, the strong/moderate/weak report; the box letters A/B are gone
  (the supplement uses "Pipeline A/B" for the pre-specified analyses). **The pre-specified analyses are still what the cluster reports, Fig. 4 (calibration),
  Fig. 5 (cases) and Tables 3-4 use: the Fig. 1 caption says so in one sentence (they compare the two sides first, same registered data, Tables 3, 4 and S10)
  and `figS_workflow` still draws the pipelines as run. Do not drop that caption sentence.** Deck slide 5 = "Framework: one registration, two pipelines, both z
  first" (picture, six steps, caption and notes rewritten; builder `part3.py` part 3d). The paragraph above ("Same formula in box B") describes the intermediate
  version with both orders in box B.
  **Markdown docs brought to the current numbers (same day, before the commit):** README ("Enhanced estimators (v2)" now names the z-first index as principal and
  lists `--cross`, `ai_definitions.py`, `volume_ai_chalfont.py --stat Z_all37`), `docs/pipeline/quickstart.md` ("What to check": 65/93, 60/93, 49/93, 44/66),
  `docs/pipeline/01-overview.md`, `docs/roadmap.md` (new "Recently delivered (2026-11-18 to 2026-12-09)" block), `scripts/chalfont/CHALFONT_PLAN.md` and
  `symreg/PIPELINE_B_FACTS.md` (dated update blocks; the 2026-10-20 results are kept as first obtained), audit sections 5 and 7 (notes pointing to sections 15 and 19).
- **Index cascade, study figure, age reference and deliverables audit (2026-12-09, later the same day; five user goals):**
  **Top-3 index cascade** (user goal: pick the three best indices and run every later experiment with them):
  `scripts/audit/ai_definitions.py --cascade` (`index_cascade()`; needs `prep_subject_features.py --roi-sd`) -> `ez_analysis_mdt/audit/ai_definitions/index_cascade.csv`,
  `_per_subject.csv`. In-house ranking by the weaker side (Table S2): Glass's delta, L - R, L/R (LI is 5th; CV ratio and z of LI have the highest AUC).
  External, index first then z against controls: temporal 59 / 60 / 61 of 93 vs LI 60; all 37 pairs 61 / 60 / 62 vs LI 61; z first 63 (L - R) and 61 (L/R) vs
  65; sequential 66 / 63 vs 67; 8-mm voxel mass 56-57 vs 57; CV ratio 38-40 of 93 (its in-house orientation does not transfer; 61 with the opposite sign).
  Sign agreement with LI >= 97 % of external subjects. Reading: the index form does not limit lateralization. Manuscript `tab:cascade` (S20), deck slide 26.
  **Study figure:** `make_manuscript_figures.py::fig2_study` = main Fig. 2 "study at a glance" (deck slides 6-7); the calibration figure moved to the
  supplement (Fig. S7). Main floats now: Tables 1 patients, 2 enhanced, 3 pipelineA, 4 rules, 5 reading (redesigned; first row = hippocampal volume beyond the
  control range, 24 of 31 called); Figs 1 overview, 2 study, 3 enhanced, 4 sensspec, 5 cases; Eqs. 1-5 (z per side, percentile index, mean, voxel z, mass index).
  **Fig. 4 redrawn** (`fig5_sens_spec`): four curves (z-first bold teal, 8-mm voxel mass, LI-first temporal, perfusion z dashed), calibrated-call markers read from
  `ez_analysis_mdt/v2/<ds>/summary.csv`, horizontal lobe bars with always-temporal first.
  **Age-matched control reference on Chalfont** (user question: in-house uses age bands, Chalfont one pooled reference; should Chalfont use bands?):
  `ai_definitions.py --age` -> `age_reference.csv`, `age_reference_per_subject.csv`, `age_reference_diagnostics.csv`. Three references: pooled (66, pre-specified),
  20-year bands (CH_20_39: 29 controls / 60 patients; CH_40_59: 27 / 19; 14 patients and 10 controls without a band stay pooled), age-adjusted (linear age term per
  side mean; unknown age = pooled end to end). TC, correct of 93, pooled / bands / age-adjusted: z-first 65 / 62 / 60 (calibrated 12/14, 11/13, 15/16), LI-first temporal
  60 / 62 / 59, LI-first all-37 61 / 62 / 59, voxel mass 57 -> 59 and 59 -> 59, sequential z-first 67 / 65 / 64. No change significant (smallest exact McNemar p 0.18
  in the table, 0.062 over all 52 comparisons); 3-9 side changes per statistic, all near-ties (pooled |statistic| <= 0.17 vs call thresholds 1.2-1.4); not an
  equivalence test. Diagnostics: control GM CBF falls 7.1 % per decade (rho -0.52), patients are younger (median 34 vs 40.5 y, p 0.009); the z-first statistic tracks
  the global offset (|stat| vs offset rho -0.45; LI-first -0.13), its control SD is 0.36 at 20-39 y vs 0.92 at >= 40 y, and the pooled calibrated false positives are
  0/29 vs 4/32. **Decision: the pooled reference stays primary (pre-specified); bands and age adjustment are sensitivity analyses; quote the z-first index as 60-65 of
  93 and say that with age-matched controls it equals the LI-first statistics (59-62).** An independent audit found the first age-adjusted version mixed references for
  the 13 unknown-age patients (59 -> 60 after the fix) and removed over-reaching wording. Manuscript: Methods pointer, one Selection sentence, supplement paragraph +
  `tab:age_reference` (S26; files table is S27) in `sec:cross_cohort`; audit doc s.21; deck slide 51 "Age-matched controls"; test
  `test_age_reference_bands_and_age_adjustment_do_not_change_the_external_result`.
  **Cluster rule at full resolution against the age bands** (`run_chalfont_pipeline.sh tc specific` under run_capped, 14:48-16:22, 0 failed ->
  `external_chalfont/results_zscore_bands/`; `age_reference_rule()` rows `scale == voxel_rule_clinical` in `age_reference.csv`): **56/93 (0.61;
  L 29/43, R 27/50) vs 49/93 (0.53) pooled**, 20 calls changed, 13 gained / 6 lost (McNemar p = 0.17); LOO controls with a strong or moderate
  call 37/66 vs 44/66; hyperperfusion-dominant maps 16 vs 24. The only statistic the bands move by more than five patients, in the direction
  the global offset predicts, but not above the majority side (50/93, one-sided p = 0.13; 59 needed) and 56 % of controls are still called.
  Decision unchanged: pooled stays primary; the rule row is in `tab:age_reference`, audit s.21, CHALFONT_PLAN, deck slide 51, and the test.
  **Manuscript and deck audit (user goal: update stale sentences, merge old and new, general audit):** three read-only audit agents (main text, supplement, deck),
  every finding checked against the outputs before it was applied. Bug found: the misdetected-cases control range for hippocampal volume used all 70 staged controls
  (incl. the 4 excluded by QC) -> `interactive_viewer.py` now takes the 66 IDs of `v2/chalfont/R_loo_controls.csv`; cut 0.099 -> 0.087, beyond the range 24 right / 7
  wrong (was 23 of 29), inside 38 / 24, wrong calls inside the range 24 of 31 (was 25 of 31); manuscript Table S13 row, Fig. S (control range), deck slide 75 and a test assert follow.
  Main text: institutional names keep "Centre"; "transit-time mapping" replaces "multi-delay acquisition" as a route (both protocols are already multi-delay);
  discordant in-house rule calls named as P015, P022, P030; sequential-rule strata by second step (z-first: HS 16/18, MRI-negative 26/42; Flow LI-first 14/18, 28/42);
  best balanced point 0.44 external / 0.48 in-house for perfusion statistics. Supplement: `tab:league` gained four rows (sequential TC LI-first 64/93, LI-first
  all-37 61/93, z-first voxel 59/93, thesis rule 29/93 with 53 no call), `tab:flowprior` the z-first sequential row, `tab:cascade` in booktabs, `tab:files` the audit
  scripts; `fig5_external_cohort` and `figS_workflow` redrawn; "enhanced estimators" -> "control-referenced estimators" throughout. 54 pages, main text 4,994 on the
  scratchpad counter, abstract 250, no undefined refs. Deck **118 slides** (builder `deck/build.py` + `part2..part6.py` in the session scratchpad): 6-7 study at a
  glance, 26 index choice, 51 age-matched controls; later slides shifted (Index form 24-25, z-first 49-50, sens/spec 64, league 67, methods by cohort 68-70,
  misdetected 74-81, conclusions 87, viewer tour 88-118); part 6 = 40 text fixes from the deck audit. Tests: 111 pass.
  Lessons: (1) one canonical list of analysed control IDs (`R_loo_controls.csv`); a table with a `group == "control"` column is not that list. (2) An idempotent
  insert script must key its guard on the text it inserts, not on a string that an earlier insert already created.
- **One name per method in every table, key table S10, thresholding formula table (2026-12-09, evening; two user goals: method names in all
  tables "simple, sleek, clean, proper English"; one table with a formula for each thresholding method):**
  **Naming key** (applies to every table of the manuscript, the figures drawn by `scripts/make_manuscript_figures.py`, the viewer's
  `MISS_METHODS` labels and the deck): names are words, not symbols; no status tags in a name ("(post hoc)", "(pre-spec.)", "(analysis 3)",
  "(FIRST)"): status is given once by a block header, a dagger (pre-specified) or the caption; sentence case; qualifiers after a comma in the
  order scope ("temporal" | "mesial" | "all regions", never "37 pairs"), map ("uncorrected flow"; transit-corrected is the unstated default),
  decision ("calibrated"; as a sub-row "calibrated calls"). Canonical names: Regional laterality index; Voxel asymmetry index; Perfusion
  z-score; Cluster rule (= the pre-specified primary rule at the clinical tier; "strong or moderate calls", "strong calls"); Z-first regional
  index; LI-first regional statistic; Voxel-wise mass (", z first"); Hippocampal volume; Amygdalar volume; Sequential rule: volume, then
  z-first index / then LI-first statistic; Logistic model: volume and ...; Cluster-size test; Multivariate classifier;
  Partial-volume-corrected LI-first statistic; Nested selection among statistics; Majority side; Thesis rule; Thesis visual / regional
  reading. Voxel rules: Primary rule, Direction-aware majority (", subtle clusters excluded"), Hypoperfusion only, Hyperperfusion only,
  Polarity flip. Thresholding: M1 Fixed threshold, M2 Quality mask and percentile, M3 False discovery rate, M4 Bonferroni, M5
  Threshold-free cluster enhancement (TFCE), M6 Random-field cluster extent, M7 Permutation cluster extent, M8 Gaussian mixture, M9 Otsu
  threshold, M10 Random voxels (negative control), M11 Quality mask and TFCE (default), M12 Quality mask and Gaussian mixture, M13 Quality
  mask and Otsu threshold. Old names that must not come back in a table: "voxel rule", "production rule", "smoothed voxel z-mass",
  "cluster-size null", "always majority", "regional normative statistic (enhanced)", "flow map" as a row qualifier.
  **Table S10 `tab:formulas` is the single key table**: 17 methods in three blocks (planned analyses; control-referenced estimators, post
  hoc; other methods compared), each with a one-line description, its statistic and its side call; every other table uses the same names
  and its caption points to S10 where a pointer existed. It sits on its own float page at `\scriptsize`.
  **Table S3 `tab:thresholding_compare` = the thresholding formula table** (no second table): part (a) Rule = ID | Method | voxels tested
  (A = brain mask with non-zero zAI, Q = quality mask) | "A voxel is retained if" (formula) | smallest cluster; part (b) = voxels, coverage,
  clusters in the 17 patients. The prose list M1-M13 and its three display equations were removed (four remarks remain). Transcribed
  from `src/thresholding.py` by an independent read of the code: M1 and M5 use the map re-standardized over A; M3/M4 p-values use a
  within-map noise scale (sqrt(pi/2) x mean of |z| at or below its median) that is ~0.41 of the map SD under a Gaussian null, so they
  are liberal (stated in the text); M6 k_min depends on smoothness and alpha only (resel volume, bounded 10-2000; `M6_VOXEL_PTHRESH`
  and `M7_CLUSTER_FORMING_Z` are defined but never used); M7 permutes |z| across voxels (seed 42) and uses the 85th percentile as the
  cluster-forming threshold; M9 maximizes between-class variance on a 256-bin histogram; M10 = 3 % of A, seeded; M11 differs from M5 in
  voxel set, input (|z| not |z'|) and height step (max/200). Prose numbers corrected (M11 coverage 4.7 %, cluster means 6-2,332).
  Other fixes on the way: Table S1 Glass's delta source cell ("d scaled by the right-side SD alone", as coded), Table 3 row
  "Magnitude-weighted absolute LI", bilateral-magnitude columns are means, thesis-rule AI = 100 LI stated in S10.
  State after these edits: manuscript 56 pages, main text 4,994 on the scratchpad counter, abstract 250, no undefined refs (tables S1-S27
  unchanged in number; S10 p. 26, S3 p. 22); deck 118 slides (builder part7.py applies the 161 name edits + 11 chart series names; slide 51 is
  now "Age-matched controls (external): no significant gain", slide 67 "League table of every lateralization method tested"); 111 tests pass.
  Workflow that kept five parallel agents from colliding: agents only wrote JSON proposals (`old` must occur exactly once; numbers, refs
  and cites preserved; private test build), one writer applied them (session scratchpad `names/`: NAMING_KEY.md, check.py, apply.py).
- **Deck protocol slides split (2026-12-01):** old slide 7 is now 7 = "Protocol check (1/2): the four analyses" (#1-#4 only)
  and 8 = "Protocol check (2/2): one template, two starting points" (parcellation, CBF start space, step 1 ASL -> T1,
  step 2 T1 -> template, resampling; callout: both cohorts use FLIRT + FNIRT, only Chalfont's step 1 is FLIRT-only
  because HCP-ASL already did it in-house). Step-1 row now says BBR (167/170 kept) and flags TC-Flow primary as a
  deviation. Slide 9 (template) gained a registered/analysed count table (180/180 HCP, 17/17 in-house, 70/66 Chalfont
  controls, 100/99 Chalfont patients; 367/362). The dense Chalfont chain slide became 11 = "Chalfont registration (1/2):
  five steps per subject" (badge | plain words | command as run) and 12 = "(2/2): template, atlas and QC"; its stale
  "Flow never scored" line now gives Flow 64/93 vs TC 60/93. Later slides moved by +2 (65 slides); slide numbers
  quoted in dated entries above them are as of their date.
  **Whole-deck restyle (2026-12-01, user goal: legible, pipeline-style, bold key facts):** every slide rewritten as
  numbered steps (accent-blue labels) + bold key numbers + a "→" takeaway, captions say what to look at, notes on
  every slide; content kept. Titles changed on many slides (e.g. 16-19, 22, 27-33, 36, 38, 44-47, 51, 56, 59-61, 64),
  so any older slide script anchored on the old titles must use the new ones. Content fixes verified against outputs:
  slide 17 mirror-Dice exclusion 61/89 Flow, 57/89 TC; 28 clusters 18-connected; 31 Otsu 15.6 %; 34 the 698/562/3883/2
  pairs are 1.96-cluster counts; 34-35 GM-mean normalisation removes the offset but is not a fix; 40 notes: the two
  in-house calibrated regional calls (P017, P029, both L) point right (both wrong); 40/45/47 PVC tried (59-60/93, no
  gain); 46/47 native-space FIRST volumes done on Chalfont; 48 TC row repeats row 3.
- **Table S2 ranking (2026-11-18, user goal):** `scripts/per_index_discrimination.py` ranks the 15 indices by
  min(sensitivity, specificity) (sens = left called left /8, spec = right called right /5), ties by balanced
  accuracy then AUC; columns `min_sens_spec`, `balanced_accuracy`, `left_correct`, `right_correct`. Glass's delta /
  simple difference / raw ratio lead (6/8, 3/5, 0.60); CV ratio (highest AUC 0.65) is one-sided (8/8, 2/5, 0.40).
  Table S1 is definitions (no ranking); main-text Table 2 and S9/S10 still AUC / balanced-accuracy ordered. Test
  `test_per_index_table_ranked_by_the_weaker_side`.
- **Audit 2026-11-04 (registration chain, index form, plain Flow, label provenance, improvement list):** audit doc §14.
  Labels: in-house = thesis Table 11 → `ez_ground_truth.py`; Chalfont = `build_subjects.py` priority (lateralisation column 47,
  laterality code 13, side column 4, regex on recruitment-log text 29 of the 93; tiers 12/34/47). AI = 200 (L−R)/(L+R): the 200 is
  cosmetic (z identical to 1e-13); six index forms give 58–61/93, none better (`scripts/audit/ai_definitions.py` →
  `ez_analysis_mdt/audit/ai_definitions/`). Plain Flow (the protocol's eASL_Flow) ≥ TC-Flow on every statistic: regional temporal
  65/93 (cal. 14/16) vs 61/93 (`ez_analysis_mdt/audit/flow_variant/`, features `v2_features/chalfont_flow/`); sequential FIRST
  volume-AI call → sign of Flow regional z̄ = **68/93 (0.73)**, best always-call result (`first_chalfont/results_flow.csv`). Rules call
  both sides (in-house L 4/8, R 3/5; Chalfont L 29/43, R 29/50): "always left" is the baseline, not the rule. Improvement list landed:
  `make_qc.py` mirror Dice + median−3·MAD rule, `prep_subject_features.py --tissue` + `analyze_v2.py --pvc`, empirical t*/Student-t
  null, cluster-size null, threshold families, nested LOO, global offset (results pending); `interactive_viewer.py --dataset chalfont`;
  `docs/pipeline/08-interactive-viewer.md` lists every map/table to open. Deck 46 slides: 4 = label provenance, 8–9 = registration
  chain + index definition, per-side bullet on the in-house slide, analysis-3 status cell corrected. **Deck conflict risk:** the
  project deck was overwritten at 14:21 and ~14:35 from scratchpad builds; the user's open PowerPoint copy may hold unsaved edits
  (the slide scripts anchor on titles and can be re-run on any version).
  Improvement list implemented the same evening (`analyze_v2.py` extensions, `prep_subject_features.py --tissue`, `make_qc.py` mirror Dice; audit §14 table): mirror-Dice QC flags 6 (no accuracy change); t* 1.80–1.85; temporal cluster-null call 20/17 at 6 % FP (TC) vs 13/12 regional; offset–direction ρ −0.43 to −0.54 persists after GM normalisation; nested LOO 61/93 TC, 58/93 Flow; PVC worse (57–58/93); FDR/Bonferroni 0 % control coverage but FP 0.12–0.20 at the statistic level. Deck: 52 slides (slide 37 = #3 vs #4 tie: McNemar 18 vs 17, p = 1.00, and the scanner-offset argument; league table after the strategies slide, Done lines on the improvement slide; 2026-11-09: four registration slides around the Chalfont chain slide — template build, three-dataset chain, one subject per dataset, calibration + mirror-Dice QC; Methods `sec:symreg` paragraph expanded to both cohorts, main text ≈ 4,996 words).
- **Manuscript state (2026-10-20):** 33 pages; Figs 1–5 + Appendix B (workflow figure, file table, Algorithms 1–5) + Appendix C
  (z-map montages S1a/S1b/S2, `case_montage` in `scripts/make_manuscript_figures.py`, 3× upsampled, PDF includes); notation
  section (`sec:notation`); multi-metric table (`tab:enhanced`), method comparison (`tab:method_comparison`), external rule
  grid (`tab:rules_external`), noise budget, demographics; references pruned to cited PMID/DOI-verified entries. Deck:
  `AsymmetryAnalysis.pptx` (43 slides, 2026-11-03: protocol-compliance table, method #3 vs #4 maps, #3 lateralization table, localization audit, thesis compliance, sensitivity/specificity figure, 2023–2026 literature and tested strategies added; 2026-10-23: 14 visual-explainer slides added — voxel/mirror walkthrough, control normative,
  distributions, calibration %, experiment distributions, noise budget, clusters/tiers, 13 thresholding methods on P016 (3 slides, rule +
  cutoff histogram + improvement each), Pipeline A, direction rule, v2 estimator, improvements map; neurologist questions 36–38; build = `build_deck.js` + `add_questions.py` in the session scratchpad). Single file,
  no backup copies (user rule).
- **Never push** `manuscript/`, `docs/manuscript/`, `docs/superpowers/` (private).

## Key directories

| Directory | Contents |
|---|---|
| `Dataset/` | 17 patients: `aparc+aseg.nii.gz`, `T1w_acpc_dc_restore.nii.gz`, `{ID}_perfusion_calib_resampled_to_T1w.nii.gz` (MNI space despite the name) |
| `DatasetControls/FM_*/` | 3 bands × 60 controls: `*_MNISpace_perfusion_calib_upsampled.nii.gz`, `aparc+aseg.nii.gz` |
| `symreg/` | symmetric template, registration scripts, `sym_perf/{ID}_{perf,aparc}_sym.nii.gz`, `PIPELINE_B_FACTS.md` |
| `src/` | `calculator.py` (15 indices), `thresholding.py` (13 methods), `freesurfer_parser.py` |
| `results_zscore/` | `groups/FM_*`, `patients/`, `asymmetry/{groups,patients,summary}`, `clinical/` |
| `results_analysis/` | per-patient regional asymmetry CSVs (Pipeline A input, `scripts/build_comprehensive_asymmetry.py`) |
| `ez_analysis_mdt/` | regional ROC/LOOCV/separability, stratified voxel-wise analyses (`clinical_*.csv`) |
| `visual_analysis/` | figures and per-patient overlays |

## Pipeline

```
1. 01_build_control_normative.py --sym       control perfusion mean/SD per band (Welford), patient perfusion z
2. 02_compute_zai.py --sym --group FM_<band>  AI = 100 (L-R)/((L+R)/2); control AI mean/SD (mirror-pooled SD,
                                             5% floor); zAI clipped ±20; clusters + direction columns
                                             (cluster_hemi, z_perf_cluster_side, z_perf_mirror_side,
                                             direction_class, ez_side_pred). One run per band.
3. 03_clinical_maps.py --sym                 GM-only zAI, 37-ROI scope, |zAI|>=3, >=50 vox
4. 04_publication_figures.py --sym           exploratory figures 10-16
5. 05_roi_discrimination.py                  Pipeline A: 15 indices x 9 aggregations, ROC vs MDT (n=13)
6. 06_clinical_interpretation.py --all       patient reports + results_zscore/clinical/cohort_concordance.csv
```

Direction rule: per-side perfusion z vs controls (threshold 2) → hypo / hyper / mixed / subtle; predicted
side = deviating hemisphere. The legacy polarity-flip fallback in `06_` (old CSVs only) keeps one pair member.
`top_lobe` in `cohort_concordance.csv` = side–lobe with the largest summed assigned volume (not largest cluster).

## Reporting tiers (06_clinical_interpretation.py defaults to clinical)

| Tier | \|zAI\| | Cluster | Volume (native 2.5-mm voxels) |
|---|---|---|---|
| Research | ≥3 | ≥50 vox | 26 mm³ (1.6) |
| Clinical (default) | ≥4 | ≥100 vox | 51 mm³ (3.3); matches PASCOM Z4C (Aslam 2022) |
| Surgical | ≥5 | ≥200 vox | 102 mm³ (6.6) |
| Native | ≥4 | ≥610 vox | 312 mm³ (20) |

**As implemented (audit 2026-10-20):** `02_` forms 18-connected clusters (`CLUSTER_CONNECTIVITY = 2`; the manuscript said 26 until 2026-11-09) at |zAI| ≥ 1.96 with ≥ 50 voxels; the tiers in `06_` and
`scripts/clinical_stratified_analysis.py` keep a 1.96-cluster when its *peak* |zAI| reaches the tier value and its extent
*at 1.96* reaches the voxel count. `03_` maps use a voxel threshold of 3 / ≥ 50. See `docs/audit/METHODS_AUDIT_2026-10-20.md`.

Primary rule: priority to temporal/hippocampal/amygdalar clusters: strong ≥3 clusters, ≥3000 vox, ≥3×
contralateral; moderate unilateral or ratio ≥2; weak smaller tilt or extratemporal only; else bilateral.

## Clinical scope — 37 ROI pairs (policy)

3 subcortical pairs (thalamus 10/49, hippocampus 17/53, amygdala 18/54) + 34 Desikan–Killiany cortical
pairs (1001–1035 / 2001–2035). Caudate, putamen, pallidum excluded. zAI maps are stored unmasked; the scope
is applied in clinical outputs (`03_`, `06_`, `interactive_viewer.py::_clinical_roi_labels()`).

## Critical technical facts

- All data on the MNI152 0.8 mm grid (227×272×227). Patient files named `*_resampled_to_T1w` are in MNI.
- HCP-ASL processing (Kirk et al. 2025, physimals/hcp-asl); 3T Siemens Prisma, 32-ch coil; multi-PLD pCASL
  2.5 mm iso (native voxel 15.6 mm³), 5 PLDs 0.2–2.2 s, label 1.5 s.
- Consensus parcellation: majority vote across the band's 60 control aparc+aseg files.
- SD floor 5% (percent-AI units) + mirror max-pooling in `02_` prevent clip-to-20 artefacts at the convexity.
- `interactive_viewer.py` (menu audited 2026-11-09, both cohorts): every symmetric-space view sits on
  `symreg/templates/T1_sym.nii.gz`; stated thresholds are the on-screen thresholds; focal views open on the strongest
  clinical-tier cluster (06_ report); region outlines = consensus parcellation (patients' own warped aparcs spill
  outside the average template, up to 7.8 % of cortex labels); #3, its clusters and CBF are shown inside the
  consensus brain only (they cover the scanner FOV; masked copies in /tmp/asym_view/); guide in
  `docs/pipeline/08-interactive-viewer.md`. **Menu = Methods order (2026-11-09):** 1-2 inputs, 3 #1 regional LI
  (Pipeline A + 05_ scores), 4-10 registration chain (affine/warped T1 recomputed with FSL, cached in
  /tmp/asym_registration/<ID>/), 11 #2 voxel AI, 12 control normative, 13 #4 zAI + calibration (11-13 open on one
  voxel and print AI -> mean/SD -> zAI), 14 clusters at 1.96, 15 clinical maps, 16 #3 (direction input), 17 direction
  classes, 18-21 decision (report, top-3, 37 regions, combined), 22 regional normative z_LI, 23 #3 on its own, 24-25
  all layers, 26-27 misdetected cases (cohort / patient; also `--misses`), 28 island cleaning, 29-30 utilities. Numbers come from `MENU`/`OPTION`; never hard-code "option N"
  (test_menu_follows_methods_order). Deck: every procedure slide carries a `code:` file:line reference and a `view:`
  option.

## Pipeline A details (`05_roi_discrimination.py`)

9 aggregation scores: signed_weighted_li (ΣA|A|/Σ|A|, all pairs), temporal_signed_li (same, temporal pairs),
mesial_temporal_li, mean_li, weighted_aai (direction-blind |LI|), anatomically_weighted (ΣwA/Σw; w=3 mesial,
2 other temporal, 0.5 elsewhere), temporal_focused_score (0.6 mesial mean + 0.4 temporal mean),
dominant_side, cohen_d. Orientation chosen empirically (AUC 0.5 is a floor). 15 indices in `src/calculator.py`;
seven signed indices are first-order equivalent (identical AUC 0.500).

## 13 thresholding methods (`src/thresholding.py`)

M1 fixed threshold (|z'|≥1.64, clusters ≥50), M2 quality mask and percentile, M3 false discovery rate, M4 Bonferroni, M5 TFCE (95th percentile of
positive TFCE, no permutation), M6 random-field cluster extent, M7 permutation cluster extent (200), M8 Gaussian mixture, M9 Otsu threshold,
M10 random voxels 3% (negative control), **M11 quality mask and TFCE (default)**, M12 quality mask and Gaussian mixture, M13 quality mask and
Otsu threshold (rules as coded: manuscript Table S3a, README). Mean coverage of the non-zero zAI region (n=17, after the 2026-10-20 validity-rule rerun): M3 32.6%, M4 3.1%, M7 1.6% (now 2–13 clusters in every patient), M11 4.7%; M8 13.5% (no longer degenerate in P025).
Comparison is coverage only, not accuracy (no voxel-wise ground truth).

## How to run

**Memory rule (2026-10-20):** launch every long run through `scripts/run_capped.sh <name> <MemoryMax> <log> -- <cmd>`
(own systemd scope, hard memory cap, no swap, detached, BLAS threads pinned) and never run two pipelines at once.
Measured per-subject peaks on the 0.8-mm grid: 01 = 1.0 GB (was 14.5 GB before the flat-index cluster fix),
02 = 4.9 GB, 03 = 1.8 GB → `CHALFONT_JOBS=5` ≈ 25 GB. Running 10–12 jobs plus the in-house rerun exhausted
61 GB; the OOM killer/systemd-oomd then killed the desktop session four times.

```bash
python symreg/build_sym_template.py
python symreg/make_jobs.py full | tr '\t' ' ' | xargs -P 8 -L 1 bash symreg/reg_subject.sh
bash symreg/run_sym_pipeline.sh            # 01 -> 02 (3 bands) -> 03 -> 06 -> thresholding
python symreg/check_full_calibration.py    # GM %|zAI|>=1.96 per patient
python scripts/build_comprehensive_asymmetry.py && python 05_roi_discrimination.py
python scripts/clinical_stratified_analysis.py   # rules x scope x tier, balanced accuracy, strata
python scripts/regional_loocv.py                 # LOOCV of regional scores
python scripts/aggregation_separability.py       # paired bootstrap ΔAUC
python scripts/make_manuscript_figures.py        # manuscript Fig 1-3 (writes to manuscript/figures)
python -m pytest -q tests
python interactive_viewer.py --subject <ID> [--png --open | --print]   # all layers (CBF, #3, #4, clinical) in FSLeyes or as PNG; menu options 24-25; --dataset chalfont --all = every patient
```

## Enhanced estimators (v2, post hoc, 2026-10-20)

`scripts/v2/prep_subject_features.py --dataset inhouse|chalfont` (ROI means + 8-mm smoothed maps on a mirror-symmetric
2.4-mm grid → `v2_features/`), then `scripts/v2/analyze_v2.py --dataset …` (regional normative LI z, smoothed voxel
hypoperfused mass, LOO-control calibration at 5 % FP → `ez_analysis_mdt/v2/<dataset>/`). Chalfont: 61/93 by sign,
balanced accuracy 0.65 (0.56–0.75), calibrated calls 12/13 correct; in-house 7–9/13 (old ASL->T1 matrices; current numbers and the z-first index `Z_all37`, 65/93, in the 2026-12-09 entry). Audit:
`docs/audit/METHODS_AUDIT_2026-10-20.md` (noise budget, global-offset direction artefact, tier definition).

## Helper scripts (`scripts/`)

`build_comprehensive_asymmetry.py` (regional tables), `per_index_discrimination.py`,
`aggregation_separability.py`, `regional_loocv.py`, `clinical_stratified_analysis.py`,
`rerun_thresholding_methods.py` (`--sym`), `localization_metrics.py` (cluster-to-lobe overlap; not reported),
`make_manuscript_figures.py`, `build_references_bib.py` (private), `resample_parcellation_to_mni.sh`.

## Code conventions

Standalone scripts at the project root; class-based analyzers; nibabel/numpy/scipy/pandas; matplotlib
dpi=300. Always report balanced accuracy and the majority-class baseline with lateralization counts.

## Key literature (verified)

- Han et al. 2026, CNS Neurosci Ther 32:e70876 — PET Z-map vs SEEG (n=120): specificity 0.94, temporal sensitivity 0.41.
- Aslam et al. 2022, J Neurosurg 138:828 — PASCOM symmetrized FDG-PET asymmetry; Z4C optimal.
- Gennari et al. 2024, Sci Rep 14:7601 — pediatric FCD: 6/16 hyperperfused, linked to spike frequency.
- Gaxiola-Valdez et al. 2017, Brain 140:2895 — postictal ASL hypoperfusion localizes SOZ.
- Mattioli et al. 2026, Neurol Sci — pediatric ASL voxel-AI raises concordance to PET level.
- Rentzeperis et al. 2023, Epilepsy Res 193:107163 — asymmetry significant only in lesional TLE.
- Biagioli et al. 2025, Epileptic Disord 27:439 — ILAE multimodal neuroimaging highlight.
- Scarabello et al. 2026, Clin Neurophysiol 191:2112368 — style/structure prototype; EZ reference tiers.

## Known issues (fixed; kept for context)

1. Patient coverage < controls → z only where patient data > 0.
2. Near-zero control SD → SD floor 5% + mirror pooling (2026-05-20).
3. White-matter noise → GM-only clinical maps.
4. zAI over-dispersion in plain MNI → symmetric registration (2026-06-23).
5. M3/M4/M7 returned zero (zero-voxel-contaminated sigma) → fixed 2026-06-23.
6. Mirrored-pair double counting in sign-based rules and cluster counts → fixed 2026-10-12 (commit 5d78234).
7. `ez_ground_truth.py` P027 evidence was a copy of P030's → fixed 2026-10-12.
8. `01_` kept a full 14-M-voxel mask per cluster (14.5 GB for ~1000 clusters) → flat voxel indices, outputs byte-identical (2026-10-20).
