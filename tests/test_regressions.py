"""
tests/test_regressions.py — regression tests for previously fixed bugs and
core invariants of the Pipeline A/B code.

Covers:
  a. ez_ground_truth label tally (L=8, R=5, B=2, U=2; P014 excluded).
  b. 02_compute_zai._classify_direction direction-of-abnormality rules.
  c. Antisymmetry of the voxelwise AI under left-right mirroring.
  d. 06_clinical_interpretation.ClinicalInterpreter._mdt_concordance.
  e. src/thresholding M3/M4/M7 do not collapse to an empty mask when the
     zAI map contains a large block of zero (no-data) voxels.
  f. interactive_viewer all-layer view (menu 'All layers', --subject/--all):
     dataset from the ID, layer files for both layouts, peak voxel with zAI
     fallback, FSLeyes command (centred, only template + clinical on), PNG.
  g. interactive_viewer menu launcher: commands built through _launch in
     record mode (template underlay, stated threshold = display threshold,
     missing layers skipped, centred on the peak) and the reference line.
  h. interactive_viewer registration views (menu 'registration'): per-dataset
     files of the chain, missing inputs reported, consensus outlines.
  i. interactive_viewer menu in the order of the Methods (option numbers from
     MENU, none hard-coded), the analysis #2 voxel AI (= 02_'s index,
     antisymmetric), regional painting sign, direction-class maps rebuilt from
     the 02_ masks, and the regional normative z equal to the v2 table.
  j. interactive_viewer misdetected cases: the side-from-text rule, the label-file
     parser, and on the real outputs every method's count equal to the published
     one, the control-range split and the reasons for the in-house misses.
"""

import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def _load_script(name: str, filename: str):
    """Import a top-level script whose filename is not a valid module name."""
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# a. Ground-truth labels
# ---------------------------------------------------------------------------

def test_ground_truth_label_tally():
    from ez_ground_truth import EZ_GROUND_TRUTH, DISCARDED

    assert len(EZ_GROUND_TRUTH) == 17
    counts = Counter(v["ez"] for v in EZ_GROUND_TRUTH.values())
    assert counts == {"L": 8, "R": 5, "B": 2, "U": 2}
    assert counts["L"] + counts["R"] == 13  # unilateral discrimination cohort


def test_p014_excluded():
    from ez_ground_truth import EZ_GROUND_TRUTH, DISCARDED

    assert "P014" in DISCARDED
    assert "P014" not in EZ_GROUND_TRUTH


# ---------------------------------------------------------------------------
# b. Direction-of-abnormality classification
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def classify_direction():
    return _load_script("compute_zai_02", "02_compute_zai.py")._classify_direction


def test_direction_hypo_on_cluster_side(classify_direction):
    cls, side, _ = classify_direction(-3.0, 0.5, "L", "R")
    assert (cls, side) == ("hypo", "L")


def test_direction_hyper_on_mirror_side(classify_direction):
    cls, side, _ = classify_direction(0.3, 3.5, "L", "R")
    assert (cls, side) == ("hyper", "R")


def test_direction_both_deviating_is_mixed(classify_direction):
    cls, _, _ = classify_direction(-3.0, 2.5, "R", "L")
    assert cls == "mixed"


def test_direction_neither_deviating_is_subtle(classify_direction):
    cls, _, _ = classify_direction(0.8, -1.2, "R", "L")
    assert cls == "subtle"


def test_direction_exact_tie_gives_no_side(classify_direction):
    _, side, _ = classify_direction(0.0, 0.0, "L", "R")
    assert side == ""


# ---------------------------------------------------------------------------
# c. AI antisymmetry under left-right mirroring
# ---------------------------------------------------------------------------

def test_ai_antisymmetry():
    rng = np.random.default_rng(0)
    L = rng.uniform(10.0, 80.0, size=(20, 24, 18))
    R = np.flip(L, axis=0)
    ai = 100.0 * (L - R) / ((L + R) / 2.0)
    np.testing.assert_allclose(ai, -np.flip(ai, axis=0), atol=1e-10)


# ---------------------------------------------------------------------------
# d. MDT concordance rule
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mdt_concordance():
    mod = _load_script("clinical_interp_06", "06_clinical_interpretation.py")
    return mod.ClinicalInterpreter._mdt_concordance


def test_mdt_concordance_agree(mdt_concordance):
    assert mdt_concordance("L", "L") == "agree"


def test_mdt_concordance_disagree(mdt_concordance):
    assert mdt_concordance("R", "L") == "disagree"


def test_mdt_concordance_bilateral(mdt_concordance):
    assert mdt_concordance("B", "B") == "agree"


def test_mdt_concordance_unclear_label(mdt_concordance):
    # signature: (prediction, mdt_ez)
    assert mdt_concordance("L", "U") == "mdt-unclear"


# ---------------------------------------------------------------------------
# e. M3/M4/M7 zero-voxel sigma regression
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def zero_heavy_data():
    """zAI volume whose brain mask is >50% zero (no-data) voxels plus a blob.

    Before the fix, the half-normal noise sigma was estimated over all
    quality-mask voxels; with a zero majority the median |zAI| was 0, so
    sigma_noise collapsed to 0 and M3/M4/M7 returned an empty mask.
    """
    from thresholding import AsymData

    shape = (32, 32, 32)
    rng = np.random.RandomState(7)
    brain = np.zeros(shape, bool)
    brain[2:-2, 2:-2, 2:-2] = True

    zai = np.zeros(shape, np.float32)
    data_region = brain.copy()
    data_region[:18] = False  # x < 18 inside brain stays exactly zero (~57%)
    zai[data_region] = rng.randn(int(data_region.sum())).astype(np.float32)

    blob = np.zeros(shape, bool)
    blob[20:28, 10:18, 10:18] = True
    zai[blob] = 8.0 + 0.5 * rng.randn(int(blob.sum())).astype(np.float32)

    frac_zero = np.mean(zai[brain] == 0)
    assert frac_zero > 0.5, frac_zero  # precondition for the regression

    perf = np.ones(shape, np.float32)  # uniform perfusion -> quality mask = brain
    return AsymData(zai, brain, perfusion=perf), blob


@pytest.mark.parametrize("method_name", ["m3_fdr", "m4_bonferroni", "m7_permutation"])
def test_mc_methods_survive_zero_voxels(zero_heavy_data, method_name):
    import thresholding

    d, blob = zero_heavy_data
    mask = getattr(thresholding, method_name)(d)
    assert mask.dtype == bool and mask.shape == blob.shape
    assert mask.any(), f"{method_name} returned an empty mask"
    assert mask[blob].mean() > 0.5, f"{method_name} missed the planted blob"


# ---------------------------------------------------------------------------
# e. Mirror-AI validity: one-sided non-positive CBF must not be accepted
#    (audit 2026-10-19; previously mean_lr > 0.001 admitted L=-30/R=+40 -> AI=-1400%)
# ---------------------------------------------------------------------------

def test_ai_valid_requires_both_sides_positive():
    mod = _load_script("compute_zai_02", "02_compute_zai.py")
    perf = np.full((6, 4, 4), 40.0)
    perf[0, 0, 0] = -30.0          # negative on one side, mirror (index 5) is +40
    perf[1, 0, 0] = 0.0            # zero on one side
    ai, valid = mod.compute_asymmetry_map(perf)
    assert not valid[0, 0, 0] and not valid[5, 0, 0]
    assert not valid[1, 0, 0] and not valid[4, 0, 0]
    assert valid[2, 0, 0] and valid[3, 0, 0]
    assert np.all(np.abs(ai) <= 200.0 + 1e-9)   # |AI| is bounded when both sides > 0
    assert ai[0, 0, 0] == 0.0


# ---------------------------------------------------------------------------
# f. interactive_viewer all-layer view
# ---------------------------------------------------------------------------
_VIEW_SHAPE = (12, 14, 10)


def _view_save(path, data):
    import nibabel as nib
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.diag([-0.8, 0.8, 0.8, 1])), str(path))


@pytest.fixture(autouse=True)
def _private_view_cache(tmp_path, monkeypatch):
    """Masked copies written by the viewer go to the test's own folder, never the shared cache."""
    import interactive_viewer as iv
    monkeypatch.setattr(iv, "VIEW_CACHE", tmp_path / "asym_view")
    monkeypatch.setattr(iv, "_MASKS", {})


def _view_tree(tmp, sid="D002", peak=(3, 5, 6), clinical=True):
    """Minimal Chalfont layout: template, CBF, #3, #4, clinical map, atlas, concordance row."""
    import interactive_viewer as iv
    t1 = np.zeros(_VIEW_SHAPE); t1[2:10, 2:12, 2:8] = 100
    _view_save(tmp / iv.SYM_T1, t1)
    res = tmp / "external_chalfont/results_zscore"
    _view_save(tmp / f"external_chalfont/sym_perf/{sid}_perf_sym.nii.gz", t1 * 0.5)
    _view_save(res / f"patients/{sid}/{sid}_vs_CH_ALL_zscore.nii.gz", np.full(_VIEW_SHAPE, -2.5))
    zai = np.zeros(_VIEW_SHAPE); zai[8, 8, 4] = -6.0
    _view_save(res / f"asymmetry/patients/{sid}/{sid}_asymmetry_zscore.nii.gz", zai)
    if clinical:
        clin = np.zeros(_VIEW_SHAPE); clin[peak] = 4.3; clin[1, 1, 1] = -2.0
        _view_save(res / f"clinical/{sid}/{sid}_clinical_zai_lateralized_significant.nii.gz", clin)
        both = clin.copy(); both[_VIEW_SHAPE[0] - 1 - peak[0], peak[1], peak[2]] = -4.3   # mirror member
        _view_save(res / f"clinical/{sid}/{sid}_clinical_zai_significant_clusters.nii.gz", both)
    _view_save(tmp / "external_chalfont/atlas/consensus_parcellation_sym.nii.gz", np.ones(_VIEW_SHAPE))
    (res / "clinical").mkdir(parents=True, exist_ok=True)
    (res / "clinical/cohort_concordance.csv").write_text(
        "patient_id,mdt_ez,mdt_confidence,algo_prediction,algo_confidence,concordance,top_lobe,top_voxels,peak_zai\n"
        f"{sid},L,,B,Bilateral,disagree,L-parietal,582,4.33\n")
    return tmp


def test_all_layers_dataset_and_files(tmp_path):
    import interactive_viewer as iv
    assert iv.dataset_of("P016") == "inhouse" and iv.dataset_of("D002") == "chalfont"
    v = iv.AllLayersView("D002", base=_view_tree(tmp_path))
    assert v.band == "CH_ALL" and v.missing() == []
    assert "reference L" in v.summary() and "B (Bilateral)" in v.summary()


def test_all_layers_peak_voxel_and_fallback(tmp_path):
    import interactive_viewer as iv
    assert iv.AllLayersView("D002", base=_view_tree(tmp_path)).peak_voxel() == (3, 5, 6)
    v = iv.AllLayersView("D002", base=_view_tree(tmp_path / "noclin", clinical=False))
    assert v.peak_voxel() == (8, 8, 4)   # no clinical map: largest |zAI|


def test_all_layers_fsleyes_command(tmp_path):
    import interactive_viewer as iv
    cmd = iv.AllLayersView("D002", base=_view_tree(tmp_path)).fsleyes_command((3, 5, 6))
    assert cmd[:6] == ["fsleyes", "-vl", "3", "5", "6", iv.SYM_T1]
    clin = next(i for i, c in enumerate(cmd) if c.endswith("significant_clusters.nii.gz"))
    assert "-d" not in cmd[clin:]          # clinical clusters (both pair members) visible
    assert cmd.count("-d") == 4            # atlas, CBF, #3, #4 start hidden


def test_all_layers_png(tmp_path):
    import interactive_viewer as iv
    v = iv.AllLayersView("D002", base=_view_tree(tmp_path, clinical=False))
    out = v.render_png(v.peak_voxel(), tmp_path / "out" / "D002.png")
    assert out.exists() and out.stat().st_size > 1000
    assert v.missing() == ["clinical"]


# ---------------------------------------------------------------------------
# g. interactive_viewer menu launcher (every FSLeyes view goes through _launch)
# ---------------------------------------------------------------------------
def _menu_viewer(tmp_path, monkeypatch):
    import interactive_viewer as iv
    _view_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(iv, "RESULTS_ROOT", "external_chalfont/results_zscore")
    monkeypatch.setattr(iv, "FIXED_ATLAS", "external_chalfont/atlas/consensus_parcellation_sym.nii.gz")
    monkeypatch.setattr(iv, "DATASET", "chalfont")
    monkeypatch.setattr(iv, "rule_focus", lambda sid, ds: (None, None))   # no 06_ report in the fixture
    v = iv.InteractiveOverlayViewer("D002")
    v._collect = []
    return iv, v


def test_menu_clinical_view_command(tmp_path, monkeypatch):
    iv, v = _menu_viewer(tmp_path, monkeypatch)
    v.view_zai_clinical()
    (title, argv), = v._collect
    assert argv[:5] == ["fsleyes", "-vl", "3", "5", "6"]            # opened on the clinical peak
    assert argv[5] == iv.SYM_T1                                     # template underlay
    both = argv.index(next(a for a in argv if a.endswith("significant_clusters.nii.gz")))
    assert argv[both + 1:both + 8] == ["-cm", "red-yellow", "-nc", "blue-lightblue", "-un", "-dr", "3"]
    nxt = argv.index(next(a for a in argv if a.endswith("lateralized_significant.nii.gz")))
    assert "-d" not in argv[both:nxt] and argv[nxt - 1] != "-d"       # both members visible ...
    assert "-d" in argv[nxt:nxt + 13]                                # ... higher-member map hidden
    assert not any(a.endswith("left_dominant.nii.gz") for a in argv)  # missing masks skipped, not passed


def test_menu_opens_on_rule_focus(tmp_path, monkeypatch):
    iv, v = _menu_viewer(tmp_path, monkeypatch)
    monkeypatch.setattr(iv, "rule_focus", lambda sid, ds: ((7, 8, 4), "rule's top cluster"))
    v.view_zai_clinical()
    (_, argv), = v._collect
    assert argv[1:5] == ["-vl", "7", "8", "4"]                      # the rule's cluster wins over the map peak


def test_menu_perfusion_z_threshold(tmp_path, monkeypatch):
    iv, v = _menu_viewer(tmp_path, monkeypatch)
    v.view_zscore_control_map()
    (_, argv), = v._collect
    z = argv.index(next(a for a in argv if a.endswith("_vs_CH_ALL_zscore.nii.gz")))
    assert argv[z + 6:z + 9] == ["-dr", "1.96", "6"]                # |z| < 1.96 transparent
    assert "-vl" not in argv                                        # whole-brain map: not centred


def test_reference_line(monkeypatch):
    import interactive_viewer as iv
    monkeypatch.setattr(iv, "EZ_GROUND_TRUTH", {
        "P016": {"ez": "R", "confidence": "Moderate"},
        "D002": {"ez": "L", "confidence": None, "group": "discrete", "ez_lobe": "frontal", "pathology": "FCD"}})
    v = iv.InteractiveOverlayViewer.__new__(iv.InteractiveOverlayViewer)
    v.patient_id = "P016"
    assert v._reference_line() == "MDT EZ: R (Moderate confidence)"
    v.patient_id = "D002"
    assert v._reference_line() == "Reference side: L (discrete; frontal; FCD)"


# ---------------------------------------------------------------------------
# h. interactive_viewer registration views
# ---------------------------------------------------------------------------
def test_registration_view_files(tmp_path):
    import interactive_viewer as iv
    base = _view_tree(tmp_path)
    rv = iv.RegistrationView("D002", base=base)
    assert rv.t1 == base / "external_chalfont/staged/D002/T1_brain.nii.gz"
    assert rv.asl2t1 == base / "external_chalfont/sym_perf/D002_asl2t1.mat"
    assert rv.labels_sym == base / "external_chalfont/atlas/consensus_parcellation_sym.nii.gz"
    miss = rv.missing()                      # fixture has CBF on T_sym but no staged inputs / warp
    assert any(m.endswith("T1_brain.nii.gz") for m in miss) and any(m.endswith("_warp.nii.gz") for m in miss)
    assert not any(m.endswith("D002_perf_sym.nii.gz") for m in miss)
    ih = iv.RegistrationView("P016", base=base)
    assert ih.asl_ref is None and ih.asl2t1 is None                 # ASL -> T1 done by HCP-ASL
    assert ih.t1 == base / "symreg/patient_brains/P016_brain.nii.gz"


def test_menu_outlines_use_consensus(tmp_path, monkeypatch):
    iv, v = _menu_viewer(tmp_path, monkeypatch)
    assert v.overlay_parc.endswith("consensus_parcellation_sym.nii.gz")   # not the patient's own warped aparc


def test_brain_masked_copies(tmp_path):
    import interactive_viewer as iv
    mask = np.zeros(_VIEW_SHAPE); mask[2:10, 2:12, 2:8] = 7          # labels inside the brain
    _view_save(tmp_path / "a/atlas.nii.gz", mask)
    z = np.full(_VIEW_SHAPE, 3.0)
    _view_save(tmp_path / "a/D002_vs_CH_ALL_zscore.nii.gz", z)
    _view_save(tmp_path / "b/D002_vs_CH_ALL_zscore.nii.gz", -z)      # same file name, other dataset
    ma = iv.brain_masked(tmp_path / "a/D002_vs_CH_ALL_zscore.nii.gz", tmp_path / "a/atlas.nii.gz")
    mb = iv.brain_masked(tmp_path / "b/D002_vs_CH_ALL_zscore.nii.gz", tmp_path / "a/atlas.nii.gz")
    assert ma != mb                                                   # no cache collision
    da = np.asanyarray(nib.load(str(ma)).dataobj)
    assert da[0, 0, 0] == 0 and da[5, 5, 5] == 3.0                    # outside zeroed, inside kept
    assert np.asanyarray(nib.load(str(mb)).dataobj)[5, 5, 5] == -3.0


# ---------------------------------------------------------------------------
# i. interactive_viewer menu in Methods order, analysis #1-#2 and direction views
# ---------------------------------------------------------------------------
def test_menu_follows_methods_order():
    import inspect
    import re
    import interactive_viewer as iv
    titles = [t for t, _ in iv.MENU]
    sections = ["Inputs", "Analysis #1", "Left-right symmetric registration", "Analyses #2 and #4", "Thresholding",
                "Direction", "Lateralization decision", "Post hoc", "All layers", "Misdetected cases", "Display aid"]
    assert [next(i for i, t in enumerate(titles) if t.startswith(sec)) for sec in sections] == list(range(len(sections)))
    names = [n for _, items in iv.MENU for n, _ in items]
    assert len(names) == len(set(names)) == len(iv.OPTION) == 30
    assert all(callable(getattr(iv.InteractiveOverlayViewer, n)) for n in names) and iv.PRINT_ONLY <= set(names)
    # numbers quoted by the deck and docs/pipeline/08-interactive-viewer.md
    quoted = {"view_regional_li": "3", "view_reg_template": "4", "render_reg_png": "10", "view_voxel_ai": "11",
              "view_control_normative": "12", "view_zai_asymmetry_map": "13", "view_zai_significant": "14",
              "view_zai_clinical": "15", "view_direction_classes": "17", "view_clinical_report": "18",
              "view_combined_presurgical": "21", "view_regional_normative": "22", "view_zscore_clusters": "23",
              "view_all_layers": "24", "render_all_layers_png": "25", "view_miss_overview": "26",
              "view_miss_case": "27", "show_quick_commands": "30"}
    assert {n: iv.OPTION[n] for n in quoted} == quoted
    body = inspect.getsource(iv).replace(iv.__doc__, "")
    assert not re.search(r"[Oo]ptions? \d", body)       # every "option N" in a note comes from OPTION


def test_island_cleaning_fixed_atlas_mask_keeps_the_37_pairs(tmp_path):
    """np.isin(x, a_set) is all False (a set is one object to numpy): option 28 showed nothing for every patient."""
    spec = importlib.util.spec_from_file_location("clean_overlay", ROOT / "clean_overlay.py")
    co = importlib.util.module_from_spec(spec)
    sys.modules["clean_overlay"] = co
    spec.loader.exec_module(co)
    atlas = np.zeros(_VIEW_SHAPE, np.int32)
    atlas[1:3], atlas[3:5], atlas[5:7] = 17, 2, 1030          # hippocampus, white matter, superior temporal
    _view_save(tmp_path / "atlas.nii.gz", atlas)
    co.set_dataset("results_zscore", str(tmp_path / "atlas.nii.gz"))
    mask = co.load_clinical_roi_mask("X", ref_shape=_VIEW_SHAPE)
    assert mask.sum() == ((atlas == 17) | (atlas == 1030)).sum() > 0 and not mask[atlas == 2].any()


def test_tour_captures_every_window_kind_and_renders_the_terminal(tmp_path):
    """--tour grabs a window when the option prints either launch message; the terminal PNG is cut to max_rows."""
    import inspect
    import interactive_viewer as iv
    from PIL import Image
    src = inspect.getsource(iv)
    assert 'print("  [+] FSLeyes launched.")' in src and 'print("FSLeyes started' in src
    tour = inspect.getsource(iv.run_tour)
    assert '"FSLeyes launched" in body' in tour and '"FSLeyes started" in body' in tour
    png, rows = iv.render_terminal_png([f"line {k}" for k in range(50)], tmp_path / "t.png", "title", cols=40, max_rows=10)
    assert rows == 10 and Image.open(png).size[1] < Image.open(
        iv.render_terminal_png([f"line {k}" for k in range(50)], tmp_path / "u.png", "title", cols=40)[0]).size[1]


def test_voxel_ai_is_02s_index_and_antisymmetric(tmp_path):
    import interactive_viewer as iv
    cbf = np.random.default_rng(0).uniform(10, 80, _VIEW_SHAPE)
    cbf[4, 6, 5] = 0                                                  # no AI where one side is not positive
    _view_save(tmp_path / "cbf.nii.gz", cbf)
    brain = np.zeros(_VIEW_SHAPE); brain[2:10, 2:12, 2:8] = 1; brain[2, 2, 2] = 0   # not mirror-symmetric
    _view_save(tmp_path / "brain.nii.gz", brain)
    ai = np.asanyarray(nib.load(str(iv.voxel_ai(tmp_path / "cbf.nii.gz", tmp_path / "brain.nii.gz", "T"))).dataobj)
    ref, _ = iv.load_script("02_compute_zai.py").compute_asymmetry_map(
        np.asanyarray(nib.load(str(tmp_path / "cbf.nii.gz")).dataobj))
    assert ai.shape == _VIEW_SHAPE
    inside = ai != 0
    assert inside.sum() > 0 and np.allclose(ai[inside], ref[inside], atol=1e-3)
    assert np.allclose(ai, -np.flip(ai, axis=0), atol=1e-3)           # AI(mirror v) = -AI(v) everywhere
    assert ai[9, 2, 2] == 0 and ai[4, 6, 5] == 0 and ai[7, 6, 5] == 0


def test_paint_regions_sign(tmp_path):
    import interactive_viewer as iv
    parc = np.zeros(_VIEW_SHAPE); parc[1:3] = 17; parc[9:11] = 53; parc[5, 5, 5] = 1001; parc[6, 5, 5] = 2001
    _view_save(tmp_path / "parc.nii.gz", parc)
    d = np.asanyarray(nib.load(str(iv.paint_regions({(17, 53): -0.2, (1001, 2001): float("nan")},
                                                    tmp_path / "parc.nii.gz", "x.nii.gz"))).dataobj)
    assert np.allclose(d[parc == 17], -0.2) and np.allclose(d[parc == 53], 0.2)   # left lower: left blue, right red
    assert d[5, 5, 5] == 0 and d[0, 0, 0] == 0


def test_direction_class_maps_match_report(tmp_path, monkeypatch):
    iv, v = _menu_viewer(tmp_path, monkeypatch)
    pos = np.zeros(_VIEW_SHAPE); pos[1:3, 1:3, 1:3] = 1; pos[1:3, 8:11, 5:7] = 1    # 02_ clusters 1 (8 vox), 2 (12)
    neg = np.flip(pos, axis=0)                                                       # their mirrors, same ids
    _view_save(tmp_path / v.zai_files["left_dominant"], pos)
    _view_save(tmp_path / v.zai_files["right_dominant"], neg)
    (tmp_path / v.zai_dir / "D002_asymmetry_cluster_report.csv").write_text(
        "direction,cluster_id,size_voxels,cluster_hemi,ez_side_pred,direction_class\n"
        "left-dominant,1,8,L,L,hypo\nleft-dominant,2,12,L,R,hyper\n"
        "right-dominant,1,8,R,L,hypo\nright-dominant,2,12,R,R,hyper\n"
        "left-dominant,3,99,L,R,subtle\n")                                         # no such cluster
    masks, other, table, mismatch = v.direction_class_maps()
    hypo = np.asanyarray(nib.load(str(masks["hypo"])).dataobj) > 0
    hyper = np.asanyarray(nib.load(str(masks["hyper"])).dataobj) > 0
    rest = np.asanyarray(nib.load(str(other)).dataobj) > 0
    a = np.zeros(_VIEW_SHAPE, bool); a[1:3, 1:3, 1:3] = True
    b = np.zeros(_VIEW_SHAPE, bool); b[1:3, 8:11, 5:7] = True
    assert (hypo == a).all() and (hyper == np.flip(b, axis=0)).all()      # one member per pair, on the predicted side
    assert (rest == (b | np.flip(a, axis=0))).all() and set(masks) == {"hypo", "hyper"}
    assert table.loc["hypo", "L"] == 1 and table.loc["hyper", "R"] == 1 and mismatch == 1


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "v2_features/inhouse/P016_roi.json").exists(),
                    reason="needs the in-house v2 features")
def test_regional_normative_equals_v2_table(monkeypatch):
    import interactive_viewer as iv
    import pandas as pd
    base = Path(iv.BASE_DIR)
    monkeypatch.chdir(base)
    iv.configure_dataset("inhouse")
    v = iv.InteractiveOverlayViewer("P016")
    _, zbar, ctrl = v.regional_normative(base / "v2_features/inhouse")
    row = pd.read_csv(base / "ez_analysis_mdt/v2/inhouse/R_patients.csv").set_index("id").loc["P016"]
    assert len(ctrl) == 60
    assert np.isclose(zbar["mesial"], row["R_mesial"]) and np.isclose(zbar["temporal"], row["R_temporal"])
    assert np.isclose(zbar["all 37"], row["R_all37"])
    aiz, zz, zfirst = v.z_first_statistic(base / "v2_features/inhouse")      # z-first index shown by the same option
    assert np.isclose(zfirst, row["Z_all37"]) and len(aiz) == 37 and aiz.abs().max() <= 1


# ---------------------------------------------------------------------------
# j. interactive_viewer misdetected cases
# ---------------------------------------------------------------------------
def test_side_from_text():
    import interactive_viewer as iv
    assert iv._side_from_text("Left temporal spikes") == "L"
    assert iv._side_from_text("R TLE") == "R"
    assert iv._side_from_text("right > left temporal slowing") == "B"       # both sides named
    assert iv._side_from_text("bitemporal onset") == "B"
    assert iv._side_from_text("Normal") == "neg"
    assert iv._side_from_text("generalised discharges") == "NL"
    assert iv._side_from_text("N/A") == "" and iv._side_from_text(None) == ""
    assert iv._side_from_text("left a message with family") == "NL"        # "left" here is not a side


def test_chalfont_label_files_parser(tmp_path):
    import interactive_viewer as iv
    script = tmp_path / "build_subjects.py"
    script.write_text(
        "k2 = src('seeg_sheet2', 'baris/x.ods [Sheet2] (N001-N059: Lateralisation)')\n"
        "    put(i, 'lateralisation', r[ci['Lateralisation']].strip(), k2)\n"
        "k = src('qc', 'gavin/qc.csv (ID, Laterality 1=right/0=left)')\n"
        "    if r[3] in ('D', 'N'): put(i, 'lat_code', {'1': 'R', '0': 'L'}.get(r[4].strip()), k)\n"
        "k = src('anon', 'oscar/anon.csv (MRI Report, EEG)')\n"
        "    put(i, 'mri_report', r['MRI Report'].strip(), k); put(i, 'eeg', r['EEG Findings'].strip(), k)\n")
    fields, files = iv.chalfont_label_files(script)
    assert fields == {"lateralisation": ["seeg_sheet2"], "lat_code": ["qc"], "mri_report": ["anon"], "eeg": ["anon"]}
    assert files["seeg_sheet2"] == "baris/x.ods [Sheet2]" and files["qc"] == "gavin/qc.csv"


_HAVE_MISS_INPUTS = all((Path(__file__).resolve().parents[1] / f).exists() for f in (
    "ez_analysis_mdt/v2/inhouse/R_patients.csv", "results_zscore/clinical/cohort_concordance.csv",
    "ez_analysis_mdt/v2/chalfont/R_patients.csv", "external_chalfont/metadata/subjects.csv"))


@pytest.mark.skipif(not _HAVE_MISS_INPUTS, reason="needs the pipeline outputs of both cohorts")
def test_miss_analysis_reproduces_published_counts(monkeypatch):
    import interactive_viewer as iv
    monkeypatch.chdir(iv.BASE_DIR)
    # Chalfont counts = the outputs on disk with the BBR ASL -> T1 matrices (2026-11-18; the polish was rejected) (manuscript and deck slides 35-62 still
    # quote the old-matrix values: rule 58, regional_z 61, regional_z_flow 65, voxel_mass 59, perfz 59, thesis 26,
    # sequential 68; see CLAUDE.md, Chalfont step 1).
    published = {"inhouse": dict(rule=7, regional_li=9, regional_z=8, voxel_mass=8, perfz=6),
                 "chalfont": dict(rule=49, regional_z=60, regional_z_flow=64, voxel_mass=57, perfz=55, thesis=29,
                                  hipp_volume=62, sequential=67)}
    for ds, counts in published.items():
        ma = iv.MissAnalysis(ds)
        u = ma.unilateral
        assert len(u) == (13 if ds == "inhouse" else 93)
        for m, k in counts.items():
            assert int((u[f"{m}_ok"] == 1).sum()) == k, (ds, m)
    # Chalfont: nearly every wrong-side call of the rule lies inside the leave-one-out controls' range (30/30 with the
    # old matrices, 37/39 now); regional z beyond the range: 12 right, 2 wrong (1 before)
    ms = ma.method_summary().set_index("method")
    assert ms.loc["rule", "wrong"] == 39 and ms.loc["rule", "within_wrong"] == 37
    assert ms.loc["regional_z", "beyond_right"] == 12 and ms.loc["regional_z", "beyond_wrong"] == 2
    # the volume control range uses the 66 analysed controls (volume_ai.csv also holds 4 staged controls excluded by QC;
    # with them the 95th percentile was 0.099 instead of the calibrated 0.087 and the counts read 23/29, 25/31; audit 2026-12-09)
    assert len(ma.controls["hipp_volume"]) == 66 and abs(ms.loc["hipp_volume", "control_cut"] - 0.087) < 0.001
    assert [int(ms.loc["hipp_volume", c]) for c in ("beyond_right", "beyond_wrong", "within_right", "within_wrong")] == [24, 7, 38, 24]


@pytest.mark.skipif(not _HAVE_MISS_INPUTS, reason="needs the in-house pipeline outputs")
def test_inhouse_rule_miss_reasons(monkeypatch):
    import interactive_viewer as iv
    monkeypatch.chdir(iv.BASE_DIR)
    c = iv.MissAnalysis("inhouse").c
    assert sorted(c.index[c["rule_miss"]]) == ["P015", "P022", "P025", "P027", "P028", "P030"]
    assert c.loc["P025", "f_extratemporal"] and c.loc["P025", "f_others_right"] and c.loc["P025", "f_top_on_ref"]
    assert c.loc["P027", "f_none_right"] and not c.loc["P027", "f_offset"]      # left-lower even without the offset
    assert c.loc["P015", "global_offset_z"] > 1.5 and c.loc["P015", "vote_subtle"] > 0.8
    # only clusters with an extreme deviation (|z| >= 2) voting: P030 turns to the reference side, P025 to no call
    assert c.loc["P030", "f_subtle"] and c.loc["P030", "rule_extreme_only"] == "R"
    assert c.loc["P025", "rule_extreme_only"] == "-" and not c.loc["P015", "f_subtle"]
    # removing the global offset (as single-subject ASL normalizes CBF) reverses P015 and P025 to the reference side
    assert c.loc["P015", "f_offset"] and c.loc["P015", "rule_offset_removed"] == "L"
    assert c.loc["P025", "rule_offset_removed"] == "L" and c.loc["P023", "rule_offset_removed"] == "L"
    assert c.loc["P028", "rule"] == "-" and c.loc["P028", "f_weak"]
    assert c.loc["P023", "regional_li"] == "R" and c.loc["P023", "regional_li_on_cut"]   # score equals the fitted cut
    assert not c.loc[["P013", "P016", "P017", "P023", "P024", "P026", "P029"], "rule_miss"].any()


@pytest.mark.skipif(not _HAVE_MISS_INPUTS, reason="needs the in-house pipeline outputs")
def test_bilateral_unclear_kept_apart(monkeypatch):
    """The patients the MDT gave no side get their own table: never scored, every method's call, agreement, control range."""
    import interactive_viewer as iv
    monkeypatch.chdir(iv.BASE_DIR)
    ma = iv.MissAnalysis("inhouse")
    b = ma.bilateral_unclear()
    assert sorted(b.index) == ["P018", "P019", "P020", "P021"] and b["ref"].isin(["B", "U"]).all()
    assert set(b.index).isdisjoint(ma.unilateral.index) and set(b.index).isdisjoint(ma.method_summary()["missed"].str.split().sum())
    assert b.loc["P019", "blind_agree"].startswith("all R")              # every blind method on the stereo-EEG majority side
    assert b.loc["P018", "rule"] == "L" and b.loc["P018", "perfz"] == "R"  # split: rule with the MRI / HD-EEG, not the stereo-EEG
    assert b.loc["P018", "sources_R"] == "interictal EEG ictal EEG invasive" and "MRI" in b.loc["P018", "sources_L"]
    # the asymmetry is no larger than healthy controls produce, as a cancelling bilateral abnormality predicts
    # (four statistics have a control range since the z-first index was added, 2026-12-09)
    assert b.loc["P020", "inside_range"] == "3/4" and b.loc[["P018", "P019", "P021"], "inside_range"].eq("4/4").all()
    assert (b["regional_z_cal"] == "-").sum() == 3 and b.loc["P020", "regional_z_cal"] == "R"
    assert (b["zfirst_cal"] == "-").all() and b.loc["P019", "zfirst"] == "R"     # the calibrated z-first index calls none of the four


def test_chalfont_step1_is_brain_to_brain():
    """2026-11-18: bet on the PD reference kept the whole head, so ASL -> T1 was head-to-brain normmi (D042 8.5 deg
    off). The script now refines the normmi initialisation with BBR on the GIF white matter and guards divergence."""
    s = (ROOT / "scripts/chalfont/reg_chalfont_subject.sh").read_text()
    cmds = [ln for ln in s.splitlines() if not ln.lstrip().startswith("#")]
    assert not any(ln.lstrip().startswith("bet ") for ln in cmds)
    assert any("-cost bbr" in ln and "-wmseg" in ln for ln in cmds)
    joined = " ".join(ln.strip() for ln in cmds)
    assert 'chalfont_io.py" step1pick' in joined and '"$ST" 15 8' in joined   # guard: 15 deg / 8 mm + fit not worse
    assert "_asl2t1_init.mat" in s and 'MODE="${2:-full}"' in s          # provenance + step1-only re-run
    assert "step1polish" not in joined   # the polish was rejected on independent checks (2026-11-19); BBR is final
    import importlib.util
    spec = importlib.util.spec_from_file_location("cio", ROOT / "scripts/chalfont/chalfont_io.py")
    cio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cio)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        a = np.eye(4)
        th = np.radians(10.0)
        b = np.array([[1, 0, 0, 0], [0, np.cos(th), -np.sin(th), 0], [0, np.sin(th), np.cos(th), 0], [0, 0, 0, 1.0]])
        np.savetxt(f"{td}/a.mat", a)
        np.savetxt(f"{td}/b.mat", b)
        img = nib.Nifti1Image(np.zeros((128, 128, 40), np.float32), np.diag([1.875, 1.875, 4.0, 1.0]))
        nib.save(img, f"{td}/mov.nii.gz")
        rot, mm = cio.rigid_gap(f"{td}/a.mat", f"{td}/b.mat", f"{td}/mov.nii.gz")
        assert abs(rot - 10.0) < 1e-6
        centre = np.array([120.0, 120.0, 80.0, 1.0])                      # dims x pixdims / 2
        assert abs(mm - np.linalg.norm(((b - a) @ centre)[:3])) < 1e-6
    # the polish perturbs about the ASL centre: a pure rotation leaves the centre where it is, a translation moves it
    c = np.array([120.0, 120.0, 80.0])
    R = cio._rigid_about(c, rx=3.0)
    assert np.allclose((R @ np.r_[c, 1.0])[:3], c) and abs(np.degrees(np.arccos((np.trace(R[:3, :3]) - 1) / 2)) - 3.0) < 1e-9
    T = cio._rigid_about(c, tz=1.0)
    assert np.allclose((T @ np.r_[c, 1.0])[:3], c + [0, 0, 1.0])


def test_per_index_table_ranked_by_the_weaker_side():
    """Table S2: ranked by min(sensitivity, specificity), so an index that works for one side only cannot lead."""
    import pandas as pd
    df = pd.read_csv(ROOT / "ez_analysis_mdt/per_index_performance_exclude.csv")
    assert (df["min_sens_spec"] - df[["sensitivity", "specificity"]].min(axis=1)).abs().max() < 1e-9
    assert (df["min_sens_spec"].diff().dropna() <= 1e-9).all()
    top = df.iloc[0]
    assert top["index"] == "glass_delta_asymmetry" and (top["left_correct"], top["right_correct"]) == (6, 3)
    cvr = df.set_index("index").loc["cv_ratio"]
    assert cvr["auc"] == df["auc"].max() and cvr["min_sens_spec"] == 0.4      # highest AUC, one-sided operating point


@pytest.mark.skipif(not all((Path(__file__).resolve().parents[1] / f).exists() for f in (
    "Dataset/reference_sources.csv", "Dataset/reference_sources_quotes.csv", "manuscript/Thesis.pdf",
    "manuscript/Manuscript_Complete.tex")) or __import__("shutil").which("pdftotext") is None,
                    reason="needs the private source coding, the thesis PDF and pdftotext")
def test_inhouse_sources_verified_against_thesis():
    import interactive_viewer as iv
    rows = iv.thesis_rows()
    assert all(sorted(rows[t]) == list(range(1, 18)) for t in (11, 12, 13, 14))   # one row per thesis patient
    v = iv.verify_inhouse_sources()
    bad = v[~v["ok"]]
    assert bad.empty, bad[["kind", "id", "column", "code", "quote"]].to_string()
    assert (v["kind"] == "tier").sum() == 17 and (v["kind"] == "quote").sum() >= 140


def test_lesion_direction_rule_matches_pipeline_and_pathology_classes():
    """The lesion-level direction call is the pipeline's own rule (02_ _classify_direction), not a copy that can drift;
    a tumour anywhere in the pathology label wins over the other classes (dual pathology)."""
    pz = _load_script("pz", "scripts/audit/perfusion_z_lateralization.py"); zai = _load_script("zai02", "02_compute_zai.py")
    for zc in (-3.0, -2.0, -1.2, 0.0, 0.7, 2.0, 4.1):
        for zm in (-2.5, -0.4, 0.0, 0.7, 1.9, 2.6):
            cls, side, _ = zai._classify_direction(zc, zm, "L", "R")
            assert pz.classify_direction(zc, zm, "L", "R") == (cls, side)
    assert pz.classify_direction(-2.4, 0.3, "L", "R") == ("hypo", "L") and pz.classify_direction(0.3, 2.4, "L", "R") == ("hyper", "R")
    assert [pz.path_group(p) for p in ("HS [histology]", "HS + ganglioglioma [histology]", "FCD + DNET + TSC", "cavernoma (suspected)", "HS + FCD", "MRI-negative", "heterotopia")] == \
           ["HS", "tumour", "tumour", "cavernoma", "HS", "MRI-negative", "other lesion"]


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "ez_analysis_mdt/perfz/chalfont/lesion_reference.csv").exists(),
                    reason="needs the lesion-mask outputs (perfusion_z_lateralization.py --dataset chalfont --lesions)")
def test_lesion_reference_counts_and_label_conflicts():
    """Lesion-mask reference: the two masks on the other side than the label stay out of every count, each patient is
    read against the same mask in controls, and the headline counts are the ones in the manuscript and the deck."""
    import pandas as pd
    L = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/lesion_reference.csv"); C = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/lesion_controls.csv")
    assert len(L) == 46 and sorted(L[L.label_matches_mask == 0].id) == ["D035", "D062"]
    ok = L[L.label_matches_mask == 1]; S = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/lesion_summary.csv").set_index("group")
    assert S.loc["all (label side = mask side)", "n"] == len(ok) == 44 and C.groupby("mask").control.nunique().eq(66).all()
    assert (int((ok.ai_lesion_z < 0).sum()), int((ok.dir_lesion == "hypo").sum()), int((ok.dir_lesion == "hyper").sum())) == (37, 10, 1)
    assert int((ok[ok.path_group == "tumour"].dir_lesion == "hyper").sum()) == 0
    assert (int(ok.zai_frac_beyond_controls.sum()), int((ok.rank_pair_at_lesion == 1).sum()), int(ok.hit4_top1.sum())) == (19, 19, 7)
    assert 0.15 < ok.ctrl_top1.mean() < 0.21 and ok.ctrl_hit.mean() > 0.7      # a cluster at the lesion is common in controls too
    D = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/direction_by_pathology.csv").set_index("group")
    assert (D.loc["rule class: hyper", "n"], D.loc["rule class: hyper", "rule_correct"], D.loc["rule class: hypo", "rule_correct"]) == (31, 10, 39)


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "ez_analysis_mdt/perfz/chalfont/label_sensitivity.csv").exists(),
                    reason="needs ez_analysis_mdt/perfz/chalfont/label_sensitivity.csv")
def test_label_sensitivity_keeps_the_recorded_reference():
    """One external side is under review (D062). The recorded reference stays primary: the 'as recorded' rows must equal the
    published counts, and the review can only add the one patient to each method."""
    import pandas as pd
    T = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/label_sensitivity.csv"); A = T[T["labels"] == "as recorded"].set_index("key"); B = T[T["labels"] == "review applied"].set_index("key")
    assert (A.nL.iloc[0], A.nR.iloc[0], B.nL.iloc[0], B.nR.iloc[0]) == (43, 50, 44, 49)
    assert A.right.to_dict() == {"rule": 49, "zfirst": 65, "zfirst_cal": 12, "zfirst_flow": 64, "sequential_zfirst": 67, "regional_z": 60, "regional_z_cal": 12, "regional_z_flow": 64,
                                 "voxel_mass": 57, "perfz": 55, "hipp_volume": 62, "hipp_volume_cal": 24, "sequential": 67}
    gain = B.right - A.right                      # the calibrated z-first call makes no call in D062, so it alone gains nothing
    assert gain.drop("zfirst_cal").eq(1).all() and gain["zfirst_cal"] == 0 and (B.called == A.called).all() and (B.balanced_accuracy - A.balanced_accuracy).between(0, 0.02).all()
    S = pd.read_csv(ROOT / "external_chalfont/metadata/subjects.csv").set_index("id")
    assert S.ez_side["D062"] == "R"       # not edited: a change of the reference is the clinical team's decision


def test_region_words_name_regions_and_lobe_words_do_not():
    """Region-level reference from the record: structures map to region pairs of the 37, lobe words give no reference."""
    pz = _load_script("pz2", "scripts/audit/perfusion_z_lateralization.py")
    assert pz.words_to_pairs("Mesial temporal") == ["amygdala", "hippocampus"] and pz.words_to_pairs("Frontal (SFG/MFG)") == ["ctx27", "ctx28", "ctx3"]
    assert pz.words_to_pairs("Precentral") == ["ctx24"] and pz.words_to_pairs("L post-central/parietal opercular low-grade neoplasm") == ["ctx22", "ctx31"]
    for lobe_only in ("Temporal", "Frontal", "Posterior temporal", "?Fronto-temporal", "Posterior quadrant", "Temporo-occipital (deep)"):
        assert pz.words_to_pairs(lobe_only) == []


@pytest.mark.skipif(not all((Path(__file__).resolve().parents[1] / f"ez_analysis_mdt/perfz/{d}/region_localization_hits.csv").exists() for d in ("chalfont", "inhouse")),
                    reason="needs the region-level outputs (perfusion_z_lateralization.py --regions)")
def test_region_level_localization_counts():
    """Region-level localization: who has a reference, the patient under label review is not scored, every hit is read
    against the controls, and the counts are the ones in the manuscript (Table S15) and the deck."""
    import pandas as pd
    P = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/region_localization_per_patient.csv").set_index("id"); H = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/region_localization_hits.csv")
    assert len(P) == 93 and P.reference.value_counts().to_dict() == {"drawn lesion": 44, "none": 29, "record": 14, "record, tentative": 6} and P.reference["D062"] == "none"
    assert P[[c for c in P.columns if c.endswith("_top3")]].notna().all().all()          # every patient gets its three regions from every analysis
    S = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/region_localization.csv"); A = S[S.reference == "all with a region reference"].set_index("key")
    assert (A.n == 64).all() and (A.top1["baseline"], A.top3["share3"], A.top3["share4_z"], A.top3["report"]) == (33, 24, 21, 16)
    assert (A.top3.drop("baseline") / 64 > A.control_top3.fillna(A.chance_top3).drop("baseline")).all()
    assert A.top3[["report", "share3", "share3_z", "li_abs", "li_side"]].max() < A.top1["baseline"] < A.top3["hypo_pct_atrophy"]   # only the calibrated + atrophy ranking beats the prior
    O = S[S.reference == "reference outside the hippocampus"].set_index("key"); assert O.top1["baseline"] == 0 and O.top3["share3_z"] == 14 and O.n.iloc[0] == 31
    hits = H[(H.method != "baseline") & H.ctrl_top3.notna()]; assert hits.ctrl_top3.between(0, 0.6).all()
    I = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/inhouse/region_localization_hits.csv"); top = I[(I.method == "li_abs") & (I.top1 == 1)]
    assert I.id.nunique() == 11 and sorted(top.id) == ["P025", "P026"]


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "ez_analysis_mdt/perfz/chalfont/region_localization_diagnosis.csv").exists(),
                    reason="needs the region-level outputs (perfusion_z_lateralization.py --regions)")
def test_calibrated_region_ranking_fixes_and_holds_out():
    """The three causes of the region-level misses and the calibrated ranking chosen on the drawn lesions:
    the thalamus is never a candidate focus, the controls' first region is spread out (calibration), and the gain holds
    on the record references, which did not inform the choice."""
    import pandas as pd
    D = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/region_localization_diagnosis.csv")
    assert (len(D), int(D.reference_beyond_control_95.sum()), int(D.outranked_by_thalamus.sum())) == (64, 17, 22)
    CF = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/region_localization_control_first.csv").set_index("method")
    assert CF.most_frequent_first["share3_z"] == "transv.temp" and CF.its_share["hypo_pct"] < CF.its_share["share3_z"] / 2
    P = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/region_localization_per_patient.csv")
    assert not P.hypo_pct_top3.str.contains("Thalamus").any() and P.hypo_pct_detail.str.contains("control percentile").all()
    S = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/chalfont/region_localization.csv").set_index(["reference", "key"])
    top3 = lambda t, k: int(S.top3[(t, k)])
    assert (top3("all with a region reference", "hypo_pct"), top3("all with a region reference", "hypo_pct_atrophy"), top3("all with a region reference", "hypohyper_pct")) == (33, 39, 25)
    assert (top3("development (drawn lesions)", "hypo_pct"), top3("test (record references)", "hypo_pct")) == (23, 10)
    assert top3("test (record references)", "hypo_pct") > top3("test (record references)", "share3_z") and S.p_top3[("test (record references)", "hypo_pct")] < 0.01
    I = pd.read_csv(ROOT / "ez_analysis_mdt/perfz/inhouse/region_localization.csv").set_index(["reference", "key"])
    assert int(I.top3[("all with a region reference", "hypo_pct")]) == 2 and 0 < I.control_top3[("all with a region reference", "hypo_pct")] < 0.4   # in-house controls now included


@pytest.mark.skipif(not all((Path(__file__).resolve().parents[1] / f"ez_analysis_mdt/perfz/{d}/region_ranking_report.csv").exists() for d in ("inhouse", "chalfont")),
                    reason="needs region_ranking_report.csv (perfusion_z_lateralization.py --regions)")
def test_clinical_report_carries_label_free_region_ranking():
    """The surgeon report names regions with the calibrated ranking for both sides, for every patient with maps
    (bilateral and unclear included), without the thalamus and without using the reference side."""
    import importlib.util
    import pandas as pd
    for d, n in (("inhouse", 17), ("chalfont", 99)):
        R = pd.read_csv(ROOT / f"ez_analysis_mdt/perfz/{d}/region_ranking_report.csv")
        assert R.id.nunique() == n and set(R.side) == {"L", "R"} and (R.region != "Thalamus").all()
        assert R.groupby(["id", "side", "method"]).size().eq(3).all() and R.evidence.isin(["hypo", "hyper", "atrophy beyond controls"]).all()
    spec = importlib.util.spec_from_file_location("ci06", ROOT / "06_clinical_interpretation.py"); ci = importlib.util.module_from_spec(spec); spec.loader.exec_module(ci)
    rr = ci.ClinicalInterpreter("P019")._region_ranking()                    # a bilateral patient: no label needed
    assert set(rr["hypo_pct"]) == {"L", "R"} and all(len(v) == 3 for v in rr["hypo_pct"].values())


def test_cross_cohort_method_comparison():
    """scripts/v2/multimetric_comparison.py --cross: what each cohort can show and which methods exceed the baseline."""
    out = ROOT / "ez_analysis_mdt/v2/cross_cohort"
    if not (out / "methods.csv").exists():
        pytest.skip("run python scripts/v2/multimetric_comparison.py --cross")
    import pandas as pd
    C = pd.read_csv(out / "cohorts.csv").set_index("cohort")
    assert C.loc["inhouse", "n_unilateral"] == 13 and C.loc["chalfont", "n_unilateral"] == 93
    assert C.loc["inhouse", "right_needed_p05"].startswith("12/13") and C.loc["chalfont", "right_needed_p05"].startswith("59/93")
    assert C.loc["chalfont", "control_sd_ai_gm_median_pct"] < 0.6 * C.loc["inhouse", "control_sd_ai_gm_median_pct"]
    M = pd.read_csv(out / "methods.csv").set_index("method")
    assert M.loc["sequential", "chalfont_right"] == 67 and M.loc["rule", "chalfont_right"] == 49 and M.loc["rule", "inhouse_right"] == 7
    above = set(M.index[M.beats_majority_baseline_in.fillna("").str.contains("chalfont")])
    assert above == {"sequential", "sequential_zfirst", "zfirst", "zfirst_flow", "regional_z_flow", "hipp_volume", "regional_z"}
    assert M.loc["zfirst", "chalfont_right"] == 65 and M.loc["zfirst", "inhouse_right"] == 9 and M.loc["sequential_zfirst", "chalfont_right"] == 67
    assert not M.beats_majority_baseline_in.fillna("").str.contains("inhouse").any()      # n = 13: 12 correct needed
    both = M[M.inhouse_status.eq("evaluated") & M.chalfont_status.eq("evaluated")]
    assert set(both.index[both.cohort_difference != "no detectable difference"]) == {"regional_z_cal", "zfirst_cal"}   # 12/14 external vs 0/1-2 in-house calls


def test_region_atlas_topography():
    """perfusion_z_lateralization.py --atlas: where hypoperfusion beyond controls is ipsilateral (external cohort)."""
    f = ROOT / "ez_analysis_mdt/perfz/chalfont/region_atlas.csv"
    if not f.exists():
        pytest.skip("run python scripts/audit/perfusion_z_lateralization.py --dataset chalfont --atlas")
    import pandas as pd
    A = pd.read_csv(f); a = A[A.stratum == "all"].set_index("region")
    assert (a.n == 93).all() and len(a) == 37
    sig = set(a.index[(a.p_mcnemar_hypo < 0.05) & (a.excess_hypo_pct > 0)])
    assert sig == {"insula", "Hippocampus", "entorhinal", "med.orbitofr"}
    assert a.at["Thalamus", "p_mcnemar_hypo"] > 0.05 and a.at["Thalamus", "contra_hypo_pct"] > 2 * a.at["Thalamus", "control_hypo_pct"]
    assert a.at["Hippocampus", "lesions_in_region"] == 28 and a.control_hypo_pct.between(4, 9).all()
    hs = A[(A.stratum == "HS")].set_index("region")
    assert hs.at["Hippocampus", "ipsi_hypo_pct"] == 28.0 and hs.at["Hippocampus", "contra_hypo_pct"] == 4.0


def test_z_first_asymmetry_forms():
    """ai_definitions.py: z first then AI (deck slide 6 proposal). The literal ratio of z inverts its sign where z_L + z_R < 0;
    the z difference matches the pipeline's AI-then-z, and the native noise budget is the same either way."""
    spec = importlib.util.spec_from_file_location("ai_definitions", ROOT / "scripts/audit/ai_definitions.py")
    D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
    import numpy as np
    r = D.z_asym("zratio_raw", np.array([-2.0, 1.0]), np.array([-0.1, -1.0]))
    assert r[0] > 0 and np.isnan(r[1])                       # left lower, both below the mean -> reads as left higher
    assert D.z_asym("zabs_raw", np.array([-2.0]), np.array([-0.1]))[0] < 0
    assert D.z_asym("zdiff_raw", np.array([-2.0]), np.array([-0.1]))[0] == -1.9
    f = ROOT / "ez_analysis_mdt/audit/ai_definitions/summary.csv"
    if not f.exists():
        pytest.skip("run python scripts/audit/ai_definitions.py --dataset both")
    import pandas as pd
    S = pd.read_csv(f).set_index(["dataset", "scale", "definition"])
    assert {"chalfont", "inhouse"} <= set(S.index.get_level_values(0))
    g = lambda *k: int(S.loc[k, "sign_agree"])
    assert g("chalfont", "regional_temporal", "ratio") == 60 and g("chalfont", "regional_temporal", "zdiff_raw") == 61
    assert g("chalfont", "regional_temporal", "zratio_raw") < 50 and g("chalfont", "regional_all37", "zratio_raw") < 50
    assert g("chalfont", "voxel8mm_all_t2", "zratio_gm") < 45
    # the percentile ratio keeps the ratio form with a positive denominator: sign of z_L - z_R, bounded, adopted over 37 pairs
    zl, zr = np.array([-2.0, 1.0, 0.3]), np.array([-0.1, -1.0, 0.3]); a = D.z_asym("zphi_raw", zl, zr)
    assert (np.sign(a) == np.sign(zl - zr)).all() and (abs(a) <= 1).all()
    assert g("chalfont", "regional_all37", "zphi_raw") == 65 and g("inhouse", "regional_all37", "zphi_raw") == 9 and g("chalfont_flow", "regional_all37", "zphi_raw") == 64
    P = pd.read_csv(ROOT / "ez_analysis_mdt/audit/ai_definitions/paired.csv").set_index(["dataset", "b"])
    r = P.loc[("chalfont", "regional_temporal/ratio")]; assert (r.a_only, r.b_only) == (11, 6) and r.p_mcnemar > 0.3   # gain within the selection margin
    # the z-first form per voxel (8-mm maps): no detectable gain over asymmetry first (overview figure, box B)
    assert g("chalfont", "voxel8mm_all_t2", "zphi_raw") == 59 and g("chalfont", "voxel8mm_all_t2", "ratio") == 57 and g("inhouse", "voxel8mm_all_t2", "zphi_raw") == 9
    r = P.loc[("chalfont", "voxel8mm_all/ratio")]; assert (r.a_only, r.b_only) == (4, 2) and r.p_mcnemar > 0.5
    sel = pd.read_csv(ROOT / "ez_analysis_mdt/audit/ai_definitions/selection.csv").set_index(["dataset", "families"])
    assert sel.loc[("chalfont", "all"), "best_variant_full"] == "regional_all37/zphi_raw" and 0.55 < sel.loc[("chalfont", "all"), "heldout_of_best_mean"] < 0.65
    nb = ROOT / "ez_analysis_mdt/audit/ai_definitions/zfirst_noise_budget_FM_40_59.csv"
    if nb.exists():
        B = pd.read_csv(nb).set_index("region")
        assert (abs(B.asym_needed_z4_pct_median / B.ai_path_needed_z4_pct - 1) < 0.05).all()   # same budget either order
        assert (B.ratio_sign_inverted_pct > 50).all() and B.loc["GM(37ROI)", "asym_needed_z4_pct_median"] > 200


def test_z_first_index_is_the_principal_regional_statistic():
    """scripts/v2/analyze_v2.py: Z_all37 = per-side z against controls -> control percentile -> (P_L - P_R)/(P_L + P_R) -> z against
    the controls' index -> mean over the 37 pairs. Counts as reported (manuscript Table 4, deck)."""
    spec = importlib.util.spec_from_file_location("analyze_v2_z", ROOT / "scripts/v2/analyze_v2.py")
    A = importlib.util.module_from_spec(spec); sys.modules.setdefault("analyze_v2_z", A); spec.loader.exec_module(A)
    import numpy as np, pandas as pd
    names = [n for _, _, n in A.PAIRS]; rng = np.random.default_rng(0)
    ctrl = pd.DataFrame(rng.normal(50, 8, (40, 2 * len(names))), columns=[f"{n}_{s}" for n in names for s in "LR"])
    x = ctrl.mean().copy(); x[f"{names[0]}_L"] -= 16; x[f"{names[1]}_R"] -= 16                # left lower in pair 0, right lower in pair 1
    ai = A.z_first_index(ctrl, x)
    assert ai[names[0]] < 0 < ai[names[1]] and (ai.abs() <= 1).all() and abs(ai[names[2]]) < 0.05
    f = ROOT / "ez_analysis_mdt/v2/chalfont/R_patients.csv"
    if not f.exists():
        pytest.skip("run python scripts/v2/analyze_v2.py --dataset chalfont")
    R = pd.read_csv(f); R = R[R.ez.isin(["L", "R"])]; call = np.where(R.Z_all37 < 0, "L", "R")
    assert len(R) == 93 and int((call == R.ez).sum()) == 65
    C = pd.read_csv(ROOT / "ez_analysis_mdt/v2/chalfont/R_loo_controls.csv"); thr = np.percentile(C.Z_all37.abs(), 95); called = R.Z_all37.abs() >= thr
    assert len(C) == 66 and int(called.sum()) == 14 and int((call[called] == R.ez[called]).sum()) == 12
    I = pd.read_csv(ROOT / "ez_analysis_mdt/v2/inhouse/R_patients.csv"); I = I[I.ez.isin(["L", "R"])]
    assert len(I) == 13 and int((np.where(I.Z_all37 < 0, "L", "R") == I.ez).sum()) == 9


def test_index_cascade_top_three_indices_end_where_li_ends():
    """2026-12-09 (user goal): the best three of the 15 indices in the in-house ranking are carried through every later stage.
    They are selected on the 13 in-house patients, so the external counts are a held-out test of that selection."""
    import pandas as pd
    spec = importlib.util.spec_from_file_location("ai_definitions", ROOT / "scripts/audit/ai_definitions.py")
    ai = importlib.util.module_from_spec(spec); spec.loader.exec_module(ai)
    sel, top, top_auc = ai.cascade_selection()
    assert top == ["glass_delta_asymmetry", "simple_difference", "ratio"]
    assert top_auc == ["cv_ratio", "zscore_asymmetry", "hyperperfusion_ratio"]
    # in-house orientation = 'negative is left' for all five; for the three carried indices that is lower perfusion on the EZ side,
    # for the CV ratio it is HIGHER perfusion on the EZ side (a lower mean raises the CV), and that orientation reverses externally
    assert all(bool(sel.loc[i, "flipped"]) for i in top + top_auc[:2])
    n_same, full_top, folds = ai.cascade_selection_stability()
    assert full_top == top and len(folds) == 13 and n_same == 4               # the selection itself is unstable: 4 of 13 leave-one-out samples
    # the index shapes, on a region pair with known values (L 40, R 50; voxel SD 8 and 10)
    roi = {"gm_mean": 45.0}
    for l, r, _ in ai.A.PAIRS:
        roi[str(l)] = dict(mean=40.0, n=100, sd=8.0); roi[str(r)] = dict(mean=50.0, n=100, sd=10.0)
    v = {k: ai.pair_values(roi, k)["hippocampus"] for k in ("ratio", "diff", "lr", "glass", "cvr")}
    assert abs(v["ratio"] - (-10 / 90)) < 1e-12 and v["diff"] == -10 and abs(v["lr"] - (-0.2)) < 1e-12
    assert abs(v["glass"] - (-1.0)) < 1e-12 and abs(v["cvr"]) < 1e-12        # (40 - 50)/10; (8/40)/(10/50) - 1
    C = pd.read_csv(ROOT / "ez_analysis_mdt/audit/ai_definitions/index_cascade.csv")
    def g(index, stage, dataset, statistic, col="correct"):
        r = C[(C["index"] == index) & C.stage.str.startswith(stage) & (C.dataset == dataset) & (C.statistic == statistic)]
        assert len(r) == 1, (index, stage, dataset, statistic, len(r)); return r.iloc[0][col]
    LI, GL, DF, RT = "laterality_index", "glass_delta_asymmetry", "simple_difference", "ratio"
    # stage 2: index first, then z against controls (external, 93 unilateral)
    assert [g(i, "2", "chalfont", f"regional_all37/{k}") for i, k in ((LI, "ratio"), (GL, "glass"), (DF, "diff"), (RT, "lr"))] == [61, 61, 60, 62]
    assert [g(i, "2", "chalfont", f"regional_temporal/{k}") for i, k in ((LI, "ratio"), (GL, "glass"), (DF, "diff"), (RT, "lr"))] == [60, 59, 60, 61]
    # stage 3: each side referenced to the controls first; the LI shape is the principal index of the manuscript
    assert [g(i, "3", "chalfont", f"regional_all37/{k}") for i, k in ((LI, "zphi_raw"), (DF, "zdiff_raw"), (RT, "zplr_raw"))] == [65, 63, 61]
    # stage 4: hippocampal volume first
    assert [g(i, "4", "chalfont", f"regional_all37/{k}") for i, k in ((LI, "zphi_raw"), (DF, "zdiff_raw"), (RT, "zplr_raw"))] == [67, 66, 63]
    # stage 5: per voxel
    assert [g(i, "5", "chalfont", f"voxel8mm_all_t2/{k}") for i, k in ((LI, "ratio"), (DF, "diff"), (RT, "lr"))] == [57, 56, 57]
    # no carried index differs from LI in a paired test at any external stage; the two top-by-AUC indices fail on the held-out cohort
    ext = C[C["index"].isin([GL, DF, RT]) & C.stage.str[0].isin(list("2345")) & C.dataset.str.startswith("chalfont")]
    assert ext.drop_duplicates(["stage", "dataset", "statistic"]).shape[0] >= 40 and ext.p_vs_li.min() > 0.25 and (ext.gained_vs_li - ext.lost_vs_li).abs().max() <= 4
    # the three are near-copies of LI once referenced to controls (same sign in >= 97 % of subjects), so they cannot end elsewhere
    s2 = ext[ext.stage.str.startswith("2") & (ext.dataset == "chalfont")]
    assert s2.sign_agree_with_li.min() >= 0.97 and s2.spearman_with_li.min() >= 0.98
    # Glass's delta has no z-first form of its own: its stage 3-4 rows are those of the simple difference
    g3 = C[(C["index"] == GL) & C.stage.str[0].isin(["3", "4"]) & C.statistic.str.contains("zdiff")]
    assert len(g3) and g3.note.str.contains("shared with simple_difference").all()
    bad = C[C["index"].isin(["cv_ratio", "zscore_asymmetry"]) & C.stage.str.startswith("2") & (C.dataset == "chalfont")]
    assert bad.correct.max() <= 46 and bad.p_vs_li.max() < 0.05
    assert g("cv_ratio", "2", "chalfont", "regional_mesial/cvr", "correct_reversed") == 61    # the in-house orientation, not the signal, fails
    # degenerate statistics are not reported: a within-subject z-score has zero mean over all pairs
    z = C[C["index"] == "zscore_asymmetry"]
    assert not ((z.statistic == "mean_li") | z.statistic.str.contains("all37")).any()
    # in-house: 13 patients cannot separate the indices (12 of 13 needed to beat the majority side)
    inh = C[C.stage.str.startswith("2") & (C.dataset == "inhouse")]
    assert inh.correct.between(6, 9).all()


def test_age_reference_bands_and_age_adjustment_do_not_change_the_external_result():
    """2026-12-09 (user goal): in-house patients are compared with the controls of their own 20-year age band, the external
    cohort with all 66 controls pooled (pre-specified).  The in-house design applied to the external cohort (bands of 29 and 27
    controls; unknown age falls back to the pooled band) and an age-regression reference on all controls are sensitivity
    analyses: no statistic changes significantly; the z-first index falls to the level of the LI-first statistics (60-62 vs 59-62),
    its changed calls are near-ties, and its control spread grows with age (audited independently the same day)."""
    import pandas as pd
    spec = importlib.util.spec_from_file_location("ai_definitions", ROOT / "scripts/audit/ai_definitions.py")
    ai = importlib.util.module_from_spec(spec); spec.loader.exec_module(ai)
    # the age-regression z equals the plain z when the controls carry no age trend, and removes a planted trend
    rng = np.random.default_rng(0); ages = pd.Series(np.linspace(20, 65, 40), index=[f"c{i}" for i in range(40)])
    noise = rng.normal(0, 1, 40); fr = pd.DataFrame({"a": 50 - 0.5 * ages.values + noise}, index=ages.index)
    z_young = ai._age_resid_z(fr, ages, pd.Series({"a": 50 - 0.5 * 25}), 25.0)["a"]; z_old = ai._age_resid_z(fr, ages, pd.Series({"a": 50 - 0.5 * 60}), 60.0)["a"]
    assert abs(z_young) < 0.6 and abs(z_old) < 0.6                       # on the line at either age
    plain = (50 - 0.5 * 25 - fr.a.mean()) / fr.a.std(ddof=1); assert plain > 1.0        # the pooled z calls the same young subject high
    assert np.isclose(ai._age_resid_z(fr, ages, pd.Series({"a": 40.0}), float("nan"))["a"], (40.0 - fr.a.mean()) / fr.a.std(ddof=1))   # unknown age: pooled z
    f = ROOT / "ez_analysis_mdt/audit/ai_definitions/age_reference.csv"
    if not f.exists():
        pytest.skip("run scripts/audit/ai_definitions.py --age")
    S = pd.read_csv(f); D = pd.read_csv(f.with_name("age_reference_diagnostics.csv")).set_index("dataset")
    def n(ref, scale, definition, ds="chalfont", col="sign_agree"):
        return S[(S.dataset == ds) & (S.reference == ref) & (S.scale == scale) & (S.definition == definition)].iloc[0][col]
    # pooled = the published numbers
    assert [n("pooled", "regional_all37", "zphi_raw"), n("pooled", "regional_temporal", "ratio"), n("pooled", "regional_all37", "ratio")] == [65, 60, 61]
    assert (n("pooled", "regional_all37", "zphi_raw", col="called_correct"), n("pooled", "regional_all37", "zphi_raw", col="n_called")) == (12, 14)
    assert n("pooled", "sequential_regional_all37", "zphi_raw") == 67
    # age bands (the in-house design) and the age-adjusted reference
    assert [n("bands", "regional_all37", "zphi_raw"), n("bands", "regional_temporal", "ratio"), n("bands", "regional_all37", "ratio")] == [62, 62, 62]
    assert [n("age_adj", "regional_all37", "zphi_raw"), n("age_adj", "regional_temporal", "ratio"), n("age_adj", "regional_all37", "ratio")] == [60, 59, 59]
    assert n("bands", "sequential_regional_all37", "zphi_raw") == 65 and n("age_adj", "sequential_regional_all37", "zphi_raw") == 64
    assert [n("pooled", "voxel8mm_all_t2", "ratio"), n("bands", "voxel8mm_all_t2", "ratio")] == [57, 59]
    main = S[S.reference.isin(["bands", "age_adj"]) & S.scale.isin(["regional_temporal", "regional_all37", "voxel8mm_all_t2", "sequential_regional_all37", "sequential_regional_temporal"])]
    assert (main.p_vs_pooled > 0.10).all() and (main.gained_vs_pooled + main.lost_vs_pooled).max() <= 10
    # every control is scored once; 79 of 93 patients have an age band, 14 fall back to the pooled controls
    b = S[(S.dataset == "chalfont") & (S.reference == "bands") & (S.scale == "regional_all37") & (S.definition == "zphi_raw")].iloc[0]
    assert (b.n_CH_20_39, b.n_CH_40_59, b.n_CH_ALL) == (60, 19, 14) and b.control_fp == n("pooled", "regional_all37", "zphi_raw", col="control_fp")
    d = D.loc["chalfont"]
    assert (d.n_controls, d.controls_age_known, d.patients_age_known) == (66, 63, 80) and (d.n_CH_20_39, d.n_CH_40_59) == (29, 27)
    # CBF depends on age in the controls, the asymmetry hardly does: this is why the reference matters little for the side
    assert d.gm_cbf_rho_age < -0.4 and d.side_cbf_n_p05 >= 70 and d.li_n_p05 <= 8 and d.li_median_abs_rho < 0.2
    # a subject without a recorded age keeps the pooled statistic end to end (audit finding: no mixture of the two references)
    P = pd.read_csv(f.with_name("age_reference_per_subject.csv")); P = P[(P.dataset == "chalfont") & (P.scale == "regional_all37") & (P.definition == "zphi_raw") & (P.role == "patient")]
    unk = P[(P.reference == "age_adj") & (P.band == "age unknown: pooled")].set_index("id").value; pooled = P[P.reference == "pooled"].set_index("id").value
    assert len(unk) >= 13 and np.allclose(unk.values, pooled.reindex(unk.index).values)
    # the changed calls are near-ties (threshold of the calibrated call ~1.2), and the z-first index, unlike LI, follows the global offset and age
    assert d.zfirst_bands_changed_max_abs_pooled < 0.05 and d.zfirst_age_adj_changed_max_abs_pooled < 0.2 and d.li_temporal_bands_changed_max_abs_pooled < 0.15
    assert d.zfirst_abs_rho_offset_patients < -0.4 and d.li_all37_abs_rho_offset_patients > -0.2
    assert d.zfirst_pooled_ctrl_sd_40plus > 2 * d.zfirst_pooled_ctrl_sd_20_39 and (d.zfirst_pooled_fp_20_39, d.zfirst_pooled_fp_40plus) == (0, 4) and (d.zfirst_bands_fp_20_39, d.zfirst_bands_fp_40plus) == (2, 2)
    assert d.offset_bands_median_pct < d.offset_age_adj_median_pct < d.offset_pooled_median_pct < 0
    # the pre-specified cluster rule re-run at full resolution against the age bands (chain of 2026-12-09): 49 -> 56 of 93, 13 gained and
    # 6 lost (not significant), fewer controls called and fewer hyperperfusion-dominant maps; 56 is still not above the majority side (59 needed)
    R = S[(S.dataset == "chalfont") & (S.scale == "voxel_rule_clinical")].set_index("reference")
    if {"pooled", "bands"} <= set(R.index):
        assert (int(R.loc["pooled"].sign_agree), int(R.loc["bands"].sign_agree)) == (49, 56)
        assert (int(R.loc["bands"].gained_vs_pooled), int(R.loc["bands"].lost_vs_pooled)) == (13, 6) and 0.10 < R.loc["bands"].p_vs_pooled < 0.25
        assert (int(R.loc["pooled"].controls_strong_moderate), int(R.loc["bands"].controls_strong_moderate)) == (44, 37)
        assert (int(R.loc["pooled"].hyper_dominant), int(R.loc["bands"].hyper_dominant)) == (24, 16)
