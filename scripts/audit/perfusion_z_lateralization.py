#!/usr/bin/env python3
"""Method #3 of the study protocol (direct perfusion z, CBF vs controls) evaluated for
lateralization and lobe-level localization, side by side with method #4 (asymmetry z).

Protocol note (G. Winston): #1 region LI on FreeSurfer parcels; #2 voxel-wise AI in symmetric
space; #3 z(v) = (CBF(v) - mean_ctrl(v)) / sd_ctrl(v); #4 z of the voxel-wise AI. Pipeline B
computes #3 in 01_build_control_normative.py but only used it to classify the hypo/hyper
direction of #4 clusters. Here #3 is scored on its own.

Per subject (patients and leave-one-out controls), within the 37-ROI gray-matter scope:
  raw z and offset-corrected z' = z - median_GM(z)  (removes the whole-brain offset vs the band)
  * hypoperfused voxels (z <= -2) per hemisphere, per lobe; mean z per hemisphere / temporal lobe
  * rules: hypo-volume side (GM, temporal), lower-mean-z side (temporal; calibrated on LOO controls)
  * localization: lobe with most hypoperfused voxels on the predicted side and on the true side
  * same lobe statistic for #4 (|zAI| >= 1.96 voxels per lobe on a side)
  * lobe-size-normalised localization: lobe with the largest hypoperfused share on the true side
Outputs: ez_analysis_mdt/perfz/<dataset>/{subjects.csv, summary.csv, localization.csv, localization_lobe_fraction.csv}
--lesions (Chalfont): hand-drawn lesion masks warped to the symmetric template -> lesion_reference.csv (per patient),
  lesion_controls.csv (same masks on the 66 controls), lesion_summary.csv, direction_per_patient.csv, direction_by_pathology.csv, label_sensitivity.csv (reference side under review)
--regions (both cohorts): region-level localization -> region_localization.csv (summary), region_localization_hits.csv,
  region_localization_per_patient.csv (top-3 regions of every method for every unilateral patient), region_features.csv (cache)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from ez_ground_truth import EZ_GROUND_TRUTH, get_unilateral_patients  # noqa: E402

LOBE_CTX = {"temporal": [1, 6, 7, 9, 15, 16, 30, 33, 34], "frontal": [3, 12, 14, 17, 18, 19, 20, 24, 27, 28, 32],
            "parietal": [8, 22, 25, 29, 31], "occipital": [5, 11, 13, 21], "insula_cingulate": [2, 10, 23, 26, 35]}
def lobe_labels(side):
    base = 1000 if side == "L" else 2000
    d = {k: [base + i for i in v] for k, v in LOBE_CTX.items()}
    d["temporal"] += [17, 18] if side == "L" else [53, 54]
    return d
SCOPE = {10, 49, 17, 53, 18, 54} | set(range(1001, 1036)) | set(range(2001, 2036))
ZT = 2.0; AIT = 1.96

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

class Scope:
    def __init__(self, parc):
        self.parc = parc; self.gm = np.isin(parc, list(SCOPE))
        self.side = {s: np.isin(parc, [l for ls in lobe_labels(s).values() for l in ls] + ([10] if s == "L" else [49])) for s in "LR"}
        self.lobes = {s: {k: np.isin(parc, v) for k, v in lobe_labels(s).items()} for s in "LR"}

def features(z, valid, sc: Scope, prefix):
    out = {}
    g = sc.gm & valid
    for tag, zz in (("raw", z), ("oc", z - np.median(z[g]) if g.any() else z)):
        hypo = (zz <= -ZT) & g; hyper = (zz >= ZT) & g
        for s in "LR":
            m = sc.side[s] & g
            out[f"{prefix}{tag}_hypo_{s}"] = int((hypo & sc.side[s]).sum()); out[f"{prefix}{tag}_hyper_{s}"] = int((hyper & sc.side[s]).sum())
            out[f"{prefix}{tag}_meanz_{s}"] = float(zz[m].mean()) if m.any() else np.nan
            t = sc.lobes[s]["temporal"] & g
            out[f"{prefix}{tag}_hypo_temporal_{s}"] = int((hypo & t).sum()); out[f"{prefix}{tag}_meanz_temporal_{s}"] = float(zz[t].mean()) if t.any() else np.nan
            for lobe, lm in sc.lobes[s].items():
                out[f"{prefix}{tag}_hypo_{lobe}_{s}"] = int((hypo & lm & g).sum())
    return out

def ai_features(zai, sc: Scope):
    out = {}; g = sc.gm & (zai != 0); sig = (np.abs(zai) >= AIT) & g
    for s in "LR":
        for lobe, lm in sc.lobes[s].items(): out[f"ai_sig_{lobe}_{s}"] = int((sig & lm).sum())
        out[f"ai_sig_{s}"] = int((sig & sc.side[s]).sum())
    return out

def loo_z(x, S, SS, C):
    n = C - 1; valid = (n >= 2) & (x > 0)
    mean = np.zeros_like(x); m2 = np.zeros_like(x); sd = np.zeros_like(x)
    mean[valid] = (S[valid] - x[valid]) / n[valid]
    m2[valid] = SS[valid] - x[valid] ** 2 - n[valid] * mean[valid] ** 2
    sd[valid] = np.sqrt(np.maximum(m2[valid], 0) / (n[valid] - 1)); sd = np.maximum(sd, 0.01)
    z = np.zeros_like(x); z[valid] = (x[valid] - mean[valid]) / sd[valid]; return np.clip(z, -20, 20), valid

def build_inhouse_accumulators(band, ids, cache):
    if cache.exists():
        d = np.load(cache); return d["S"], d["SS"], d["C"]
    S = SS = C = None
    for i, cid in enumerate(ids):
        x = nib.load(str(ROOT / "symreg/sym_perf" / f"{cid}_perf_sym.nii.gz")).get_fdata(dtype=np.float32).astype(np.float64)
        if S is None: S = np.zeros_like(x); SS = np.zeros_like(x); C = np.zeros(x.shape, np.int32)
        v = x > 0; S[v] += x[v]; SS[v] += x[v] ** 2; C[v] += 1
        print(f"    acc {band} {i+1}/{len(ids)}", flush=True)
    np.savez(cache, S=S, SS=SS, C=C); return S, SS, C

def run(dataset, out):
    rows = []
    if dataset == "inhouse":
        bands = {"FM_20_39": ["P013", "P015", "P016", "P017", "P019", "P020", "P026", "P028", "P029", "P030"],
                 "FM_40_59": ["P018", "P021", "P022", "P023", "P024", "P027"], "FM_60_79": ["P025"]}
        uni = set(get_unilateral_patients())
        for band, pats in bands.items():
            parc = nib.load(str(ROOT / "results_zscore/groups" / band / "consensus_parcellation.nii.gz")).get_fdata().astype(int); sc = Scope(parc)
            for p in pats:
                z = nib.load(str(ROOT / "results_zscore/patients" / p / f"{p}_vs_{band}_zscore.nii.gz")).get_fdata(dtype=np.float32)
                zai = nib.load(str(ROOT / "results_zscore/asymmetry/patients" / p / f"{p}_asymmetry_zscore.nii.gz")).get_fdata(dtype=np.float32)
                gt = EZ_GROUND_TRUTH[p]; side = gt["ez"] if p in uni else None
                rows.append(dict(id=p, kind="patient", band=band, truth=side, lobe=("parietal" if p == "P025" else "temporal") if side else None,
                                 group="inhouse", **features(z, z != 0, sc, "p_"), **ai_features(zai, sc))); print("   ", p, flush=True)
            ids = sorted(d.name for d in (ROOT / "DatasetControls" / band).iterdir() if d.is_dir())
            S, SS, C = build_inhouse_accumulators(band, ids, ROOT / "results_zscore/groups" / band / "perf_loo_accumulators.npz")
            for i, cid in enumerate(ids):
                x = nib.load(str(ROOT / "symreg/sym_perf" / f"{cid}_perf_sym.nii.gz")).get_fdata(dtype=np.float32).astype(np.float64)
                z, valid = loo_z(x, S, SS, C); rows.append(dict(id=cid, kind="control", band=band, truth=None, lobe=None, group="control", **features(z.astype(np.float32), valid, sc, "p_")))
                if i % 10 == 0: print(f"    ctrl {band} {i+1}/{len(ids)}", flush=True)
    else:
        E = ROOT / "external_chalfont"; parc = nib.load(str(E / "atlas/consensus_parcellation_sym.nii.gz")).get_fdata().astype(int); sc = Scope(parc)
        ev = pd.read_csv(E / "results_zscore/lateralization/eval_per_patient.csv"); ev = ev[(ev.tier == "clinical") & (ev.scope == "37roi") & (ev.rule == "direction")].set_index("patient")
        pats = sorted(d.name for d in (E / "results_zscore/patients").iterdir() if d.is_dir())
        for p in pats:
            z = nib.load(str(E / "results_zscore/patients" / p / f"{p}_vs_CH_ALL_zscore.nii.gz")).get_fdata(dtype=np.float32)
            zai = nib.load(str(E / "results_zscore/asymmetry/patients" / p / f"{p}_asymmetry_zscore.nii.gz")).get_fdata(dtype=np.float32)
            truth = ev.truth.get(p); lobe = ev.ez_lobe.get(p); grp = ev.group.get(p, p[0])
            rows.append(dict(id=p, kind="patient", band="CH_ALL", truth=truth if isinstance(truth, str) else None, lobe=lobe if isinstance(lobe, str) else None, group=grp,
                             **features(z, z != 0, sc, "p_"), **ai_features(zai, sc))); print("   ", p, flush=True)
        acc = np.load(E / "results_zscore/asymmetry/groups/CH_ALL/loo_accumulators.npz"); S, SS, C = acc["Sp"], acc["SSp"], acc["Cp"]
        for i, cid in enumerate(acc["ids"]):
            x = nib.load(str(E / "sym_perf" / f"{cid}_perf_sym.nii.gz")).get_fdata(dtype=np.float32).astype(np.float64)
            z, valid = loo_z(x, S, SS, C); rows.append(dict(id=cid, kind="control", band="CH_ALL", truth=None, lobe=None, group="control", **features(z.astype(np.float32), valid, sc, "p_")))
            if i % 10 == 0: print(f"    ctrl {i+1}/{len(acc['ids'])}", flush=True)
    df = pd.DataFrame(rows); out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "subjects.csv", index=False); return df

def evaluate(df, out, dataset):
    pat = df[(df.kind == "patient") & df.truth.isin(["L", "R"])].copy(); ctl = df[df.kind == "control"].copy()
    nL, nR = (pat.truth == "L").sum(), (pat.truth == "R").sum(); maj = max(nL, nR); maj_side = "L" if nL >= nR else "R"
    res = []
    def score(name, pred, stat_pat=None, stat_ctl=None, thr=None, ctl_called=None):
        ok = (pred == pat.truth); called = pred.isin(["L", "R"])
        sL = ok[pat.truth == "L"].mean() if nL else np.nan; sR = ok[pat.truth == "R"].mean() if nR else np.nan
        lo, hi = wilson(int(ok.sum()), len(pat))
        res.append(dict(dataset=dataset, rule=name, n=len(pat), nL=nL, nR=nR, agree=int(ok.sum()), balanced_acc=round(float(np.nanmean([sL, sR])), 3), sens_L=round(float(sL), 2), sens_R=round(float(sR), 2),
                        wilson_lo=round(lo, 3), wilson_hi=round(hi, 3), n_called=int(called.sum()), correct_called=int(ok[called].sum()),
                        majority_baseline=f"{maj}/{len(pat)} ({maj_side})", threshold=None if thr is None else round(float(thr), 3), control_call_rate=None if ctl_called is None else round(float(ctl_called), 3)))
    for tag in ("raw", "oc"):
        for scope_ in ("", "_temporal"):
            hL, hR = pat[f"p_{tag}_hypo{scope_}_L"], pat[f"p_{tag}_hypo{scope_}_R"]
            pred = np.where(hL > hR, "L", np.where(hR > hL, "R", "B")); score(f"#3 {tag}: more hypoperfused voxels (z<=-2){scope_ or ' GM'}", pd.Series(pred, index=pat.index))
            # lower mean z side, calibrated on controls
            d = pat[f"p_{tag}_meanz{scope_}_L"] - pat[f"p_{tag}_meanz{scope_}_R"]; dc = ctl[f"p_{tag}_meanz{scope_}_L"] - ctl[f"p_{tag}_meanz{scope_}_R"]
            score(f"#3 {tag}: lower mean z side (sign){scope_ or ' GM'}", pd.Series(np.where(d < 0, "L", "R"), index=pat.index))
            thr = np.nanpercentile(np.abs(dc), 95); pred = np.where(np.abs(d) < thr, "none", np.where(d < 0, "L", "R"))
            score(f"#3 {tag}: lower mean z side, calibrated 5% FP{scope_ or ' GM'}", pd.Series(pred, index=pat.index), thr=thr, ctl_called=(np.abs(dc) >= thr).mean())
        # hypo-volume LI calibrated
        hL, hR = pat[f"p_{tag}_hypo_L"], pat[f"p_{tag}_hypo_R"]; li = (hL - hR) / (hL + hR).replace(0, np.nan)
        cL, cR = ctl[f"p_{tag}_hypo_L"], ctl[f"p_{tag}_hypo_R"]; cli = ((cL - cR) / (cL + cR).replace(0, np.nan)).abs(); thr = np.nanpercentile(cli, 95)
        pred = np.where(li.abs() < thr, "none", np.where(li > 0, "L", "R")); score(f"#3 {tag}: hypo-volume LI calibrated 5% FP GM", pd.Series(pred, index=pat.index), thr=thr, ctl_called=(cli >= thr).mean())
    # #4 reference: more |zAI|>=1.96 voxels on a side is NOT meaningful (antisymmetric) -> report from existing evaluations instead
    summ = pd.DataFrame(res); summ.to_csv(out / "summary.csv", index=False)
    # localization
    loc = []
    lob = list(LOBE_CTX)
    for _, r in pat.iterrows():
        if r.lobe not in lob: continue
        for tag in ("raw", "oc"):
            for which, side in (("true side", r.truth), ("pred side", "L" if r[f"p_{tag}_hypo_L"] > r[f"p_{tag}_hypo_R"] else "R")):
                counts = {l: r[f"p_{tag}_hypo_{l}_{side}"] for l in lob}; best = max(counts, key=counts.get) if sum(counts.values()) > 0 else "none"
                loc.append(dict(id=r.id, method=f"#3 {tag}", basis=which, ez_lobe=r.lobe, pred_lobe=best, hit=int(best == r.lobe)))
        for which, side in (("true side", r.truth),):
            counts = {l: r[f"ai_sig_{l}_{side}"] for l in lob}; best = max(counts, key=counts.get) if sum(counts.values()) > 0 else "none"
            loc.append(dict(id=r.id, method="#4 |zAI|>=1.96", basis=which, ez_lobe=r.lobe, pred_lobe=best, hit=int(best == r.lobe)))
    loc = pd.DataFrame(loc); loc.to_csv(out / "localization_per_patient.csv", index=False)
    if len(loc):
        agg = loc.groupby(["method", "basis"]).agg(n=("hit", "size"), hits=("hit", "sum")).reset_index(); agg["rate"] = (agg.hits / agg.n).round(3)
        base = loc[loc.method == "#4 |zAI|>=1.96"].ez_lobe.value_counts(); agg["majority_lobe"] = f"{base.index[0]} {base.iloc[0]}/{base.sum()} ({base.iloc[0]/base.sum():.2f})"
        agg["pred_lobe_mix"] = agg.apply(lambda a: loc[(loc.method == a.method) & (loc.basis == a.basis)].pred_lobe.value_counts().to_dict(), axis=1)
        agg.to_csv(out / "localization.csv", index=False); print(agg.to_string())
        lobe_fraction_localization(pat, dataset, out)
    print(summ.to_string())
    # control FP of the hypo-volume rule at the asymmetric-count level: fraction of controls with |LI_hypo| >= patients' median
    ctl_desc = {f"{tag}_hypo_total_median": float((ctl[f"p_{tag}_hypo_L"] + ctl[f"p_{tag}_hypo_R"]).median()) for tag in ("raw", "oc")}
    ctl_desc |= {f"{tag}_hypo_total_median_patients": float((pat[f"p_{tag}_hypo_L"] + pat[f"p_{tag}_hypo_R"]).median()) for tag in ("raw", "oc")}
    json.dump(ctl_desc, open(out / "hypo_volume_descriptives.json", "w"), indent=1); print(ctl_desc)

def lobe_fraction_localization(pat, dataset, out):
    """Lobe-size-normalised localization on the true side: the lobe whose share of hypoperfused voxels (count / lobe
    size in the consensus parcellation) is largest, so the large frontal lobe does not win by size alone."""
    parcs = ({"CH_ALL": ROOT / "external_chalfont/atlas/consensus_parcellation_sym.nii.gz"} if dataset == "chalfont" else
             {b: ROOT / "results_zscore/groups" / b / "consensus_parcellation.nii.gz" for b in ("FM_20_39", "FM_40_59", "FM_60_79")})
    sizes = {}
    for band, f in parcs.items():
        parc = nib.load(str(f)).get_fdata().astype(int)
        sizes[band] = {(lobe, s): int(np.isin(parc, labs).sum()) for s in "LR" for lobe, labs in lobe_labels(s).items()}
    rows = []
    for _, r in pat[pat.lobe.isin(list(LOBE_CTX))].iterrows():
        for tag in ("raw", "oc"):
            frac = {l: r[f"p_{tag}_hypo_{l}_{r.truth}"] / sizes[r.band][(l, r.truth)] for l in LOBE_CTX}
            best = max(frac, key=frac.get) if sum(frac.values()) > 0 else "none"
            rows.append(dict(id=r.id, method=f"#3 {tag} frac", basis="true side", ez_lobe=r.lobe, pred_lobe=best, hit=int(best == r.lobe)))
    fr = pd.DataFrame(rows); fr.to_csv(out / "localization_lobe_fraction.csv", index=False)
    if len(fr): print(fr.groupby("method").hit.agg(["sum", "size"]).to_string())

# ---------------------------------------------------------------------------------------------------------------------
# Lesion-mask reference (Chalfont): hand-drawn lesion masks in native T1 space are the only voxel-level reference in
# either cohort. They answer two questions the side label cannot: (1) do the regions our maps name sit at the lesion,
# (2) is the lesion hypo- or hyperperfused, per pathology, judged against the same location in controls.
LESION_SRC = Path("/home/amin/multimodal/chalfont/data14/gavin/data.lesion.masks")
LESION_ORDER = ("new.masks/update/{i}_lesion*.nii.gz", "flair.t1.with.olivia/{i}_Lesion.nii.gz",
                "flair.t1.updated/{i}_Lesion.nii.gz", "flair.t1.original/{i}_Lesion.nii.gz")   # latest correction first
RING_MM = 8.0   # perilesional shell: about two native ASL voxels (3.75 x 3.75 x 4 mm)

def lesion_file(i):
    for pat in LESION_ORDER:
        g = sorted(LESION_SRC.glob(pat.format(i=i)))
        if g: return g[0]
    return None

def path_group(p):
    """Pathology class for the direction question. A tumour anywhere in the label wins (dual pathology), then cavernoma."""
    p = str(p).lower()
    if p in ("nan", "", "na") or "mri-negative" in p: return "MRI-negative"
    if any(k in p for k in ("dnet", "gangliogl", "tumour")): return "tumour"
    if "cavernoma" in p: return "cavernoma"
    if p.startswith("hs"): return "HS"
    if "fcd" in p: return "FCD"
    if "gliosis" in p: return "gliosis"
    return "other lesion"

def classify_direction(z_a, z_b, side_a, side_b, thr=ZT):
    """Same decision as 02_compute_zai.py::_classify_direction: the side whose perfusion z leaves the control range
    (|z| >= thr) is the predicted side, whether it is low (hypo) or high (hyper); both -> mixed, neither -> subtle,
    and in those two cases the side with the larger |z|."""
    da, db = abs(z_a) >= thr, abs(z_b) >= thr
    if da and not db: return ("hyper" if z_a > 0 else "hypo"), side_a
    if db and not da: return ("hyper" if z_b > 0 else "hypo"), side_b
    if abs(z_a) == abs(z_b): return ("mixed" if da else "subtle"), ""
    return ("mixed" if da else "subtle"), (side_a if abs(z_a) > abs(z_b) else side_b)

def warp_lesions(ids):
    """Native-T1 lesion mask -> symmetric template with the subject's own fnirt warp (step c of reg_chalfont_subject.sh)."""
    import subprocess
    E = ROOT / "external_chalfont"; out = E / "lesions_sym"; out.mkdir(exist_ok=True); done = {}
    for i in ids:
        src = lesion_file(i); dst = out / f"{i}_lesion_sym.nii.gz"
        if src is None: continue
        if not dst.exists():
            subprocess.run(["applywarp", f"--in={src}", f"--ref={ROOT / 'symreg/templates/T1_sym.nii.gz'}", f"--warp={E / 'sym_perf' / f'{i}_warp.nii.gz'}",
                            f"--out={dst}", "--interp=trilinear", "--datatype=float"], check=True)
            h = nib.load(str(dst)); nib.save(nib.Nifti1Image((h.get_fdata(dtype=np.float32) > 0.5).astype(np.uint8), h.affine), str(dst))
            print("    warped", i, flush=True)
        done[i] = (src, dst)
    return done

def _pair_ai(x, a, b):
    """Percent asymmetry of mean CBF between a mask and its mirror, over voxels valid on both sides: 200 (a - b) / (a + b)."""
    va, vb = x[a], x[b]; ok = (va > 0) & (vb > 0)
    if ok.sum() < 10: return np.nan
    ma, mb = float(va[ok].mean()), float(vb[ok].mean()); return 200.0 * (ma - mb) / (ma + mb)

def _loo_median_z(x, idx, acc):
    S, SS, C = acc; xv = x[idx].astype(np.float64); n = C[idx] - 1; ok = (n >= 2) & (xv > 0)
    if ok.sum() < 10: return np.nan
    mean = (S[idx][ok] - xv[ok]) / n[ok]; var = (SS[idx][ok] - xv[ok] ** 2 - n[ok] * mean ** 2) / (n[ok] - 1)
    return float(np.median(np.clip((xv[ok] - mean) / np.maximum(np.sqrt(np.maximum(var, 0)), 0.01), -20, 20)))

def lesion_reference(out):
    from importlib import import_module
    from scipy import ndimage as ndi
    names = import_module("02_compute_zai").REGION_NAMES
    E = ROOT / "external_chalfont"; sub = pd.read_csv(E / "metadata/subjects.csv").set_index("id")
    pat = pd.read_csv(out / "subjects.csv"); pat = pat[(pat.kind == "patient") & pat.truth.isin(["L", "R"])].set_index("id")
    ev = pd.read_csv(E / "results_zscore/lateralization/eval_per_patient.csv"); ev = ev[(ev.tier == "clinical") & (ev.scope == "37roi") & (ev.rule == "direction")].set_index("patient")
    done = warp_lesions(sorted(pat.index))
    parc = nib.load(str(E / "atlas/consensus_parcellation_sym.nii.gz")).get_fdata().astype(np.int32); shape = parc.shape; nx = shape[0]
    aff = nib.load(str(E / "atlas/consensus_parcellation_sym.nii.gz")).affine; left_is_low = aff[0, 0] > 0   # x step negative here: index 0 = right
    scope = np.isin(parc, list(SCOPE)); pflat = parc.ravel(); lobe_of = {l: k for s in "LR" for k, v in lobe_labels(s).items() for l in v} | {10: "thalamus", 49: "thalamus"}
    rad = int(round(RING_MM / 0.8)); g = np.ogrid[-rad:rad + 1, -rad:rad + 1, -rad:rad + 1]; ball = (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) <= rad ** 2
    def mirror(idx):
        i, j, k = np.unravel_index(idx, shape); return np.ravel_multi_index((nx - 1 - i, j, k), shape)
    def fold(idx):   # every voxel to the low-index hemisphere, so a mirrored cluster pair counts once
        i, j, k = np.unravel_index(idx, shape); return np.unique(np.ravel_multi_index((np.minimum(i, nx - 1 - i), j, k), shape))
    masks = {}
    for i, (src, dst) in done.items():
        m = nib.load(str(dst)).get_fdata(dtype=np.float32) > 0
        if not m.any(): continue
        sl = tuple(slice(max(a.min() - rad - 1, 0), a.max() + rad + 2) for a in np.where(m)); big = np.zeros_like(m); big[sl] = ndi.binary_dilation(m[sl], structure=ball)
        a = np.flatnonzero(m); ring = np.flatnonzero(big & ~m & scope); near = np.flatnonzero(big)
        ii = np.unravel_index(a, shape)[0]; side = "L" if ((ii > (nx - 1) / 2).mean() > 0.5) == (not left_is_low) else "R"
        inscope = pflat[a][np.isin(pflat[a], list(SCOPE))]; basis = "lesion"
        if len(inscope) < 0.1 * len(a): inscope = pflat[ring]; basis = "ring"     # white-matter lesion: name it by the cortex around it
        lab, cnt = np.unique(inscope, return_counts=True); o = np.argsort(-cnt); share = cnt[o] / max(cnt.sum(), 1)
        masks[i] = dict(a=a, b=mirror(a), ring=ring, ringb=mirror(ring), near=near, fnear=fold(near), side=side, ml=len(a) * 0.512 / 1000, src=str(src.relative_to(LESION_SRC)),
                        ref_basis=basis, ref_regions=[names.get(int(l), str(l)) for l, s in zip(lab[o], share) if s >= 0.10], ref_top=names.get(int(lab[o][0]), "none") if len(lab) else "none",
                        ref_lobe=lobe_of.get(int(lab[o][0]), "none") if len(lab) else "none")
    ids = sorted(masks); print(f"  {len(ids)} lesion masks in symmetric space", flush=True)
    pair_labs = [(l, r) for l, r in [(10, 49), (17, 53), (18, 54)] + [(1000 + k, 2000 + k) for k in range(1, 36)] if l in names and (pflat == l).any()]
    ridx = {l: np.flatnonzero(pflat == l) for pr in pair_labs for l in pr}; bare = lambda n: n.split("-", 1)[-1]
    def region_ranks(zai, z):
        """Regions ordered by the share of their voxels that are flagged: #4 per pair (|zAI| >= 1.96), #3 per side (z <= -2)."""
        f4, f3 = {}, {}
        for l, r in pair_labs:
            v = np.abs(zai.ravel()[ridx[l]]); v = v[v != 0]; f4[bare(names[l])] = float((v >= AIT).mean()) if len(v) else 0.0
            for lab in (l, r):
                w = z[ridx[lab]]; w = w[w != 0]; f3[names[lab]] = float((w <= -ZT).mean()) if len(w) else 0.0
        return sorted(f4, key=f4.get, reverse=True), sorted(f3, key=f3.get, reverse=True)
    def pair_rank(sig, m):
        """Rank by size of the largest #4 cluster pair touching the lesion (+ ring); pairs folded to one hemisphere."""
        half = np.zeros(shape, bool); half[: nx // 2] = (sig != 0)[: nx // 2] | (sig != 0)[::-1][: nx // 2]
        lab, nlab = ndi.label(half, structure=ndi.generate_binary_structure(3, 2)); order = np.argsort(-np.bincount(lab.ravel())[1:]) + 1; pos = {l: k + 1 for k, l in enumerate(order)}
        return lab.ravel(), pos, nlab
    def rank_at(labflat, pos, m):
        t = set(np.unique(labflat[m["fnear"]])) - {0}; return min((pos[l] for l in t), default=np.nan)
    load = lambda f: nib.load(str(f)).get_fdata(dtype=np.float32)
    def zai_stats(zai, sig, m):
        v = zai.ravel()[m["a"]]; ok = v != 0; s = sig.ravel()
        return dict(zai_frac=float((np.abs(v[ok]) >= AIT).mean()) if ok.sum() >= 10 else np.nan, zai_hit=int((s[m["a"]] != 0).any()), zai_hit_near=int((s[m["near"]] != 0).any()))
    # ---- controls: the same masks on the 66 leave-one-out control maps = what the lesion location shows without a lesion
    acc = np.load(E / "results_zscore/asymmetry/groups/CH_ALL/loo_accumulators.npz"); A = (acc["Sp"].ravel(), acc["SSp"].ravel(), acc["Cp"].ravel()); crow = []
    for n, c in enumerate(acc["ids"]):
        x = load(E / "sym_perf" / f"{c}_perf_sym.nii.gz").ravel(); pc = E / "results_zscore/asymmetry/pseudo_controls" / c
        zai = load(pc / f"{c}_asymmetry_zscore.nii.gz"); sig = load(pc / f"{c}_asymmetry_significant.nii.gz"); labflat, pos, _ = pair_rank(sig, None)
        for i in ids:
            m = masks[i]; za, zb = _loo_median_z(x, m["a"], A), _loo_median_z(x, m["b"], A)
            cls, _ = classify_direction(za, zb, "a", "b") if np.isfinite(za) and np.isfinite(zb) else ("none", "")
            crow.append(dict(control=c, mask=i, ai_lesion=_pair_ai(x, m["a"], m["b"]), ai_ring=_pair_ai(x, m["ring"], m["ringb"]), z_lesion=za, z_mirror=zb, rule_class=cls, rank=rank_at(labflat, pos, m), **zai_stats(zai, sig, m)))
        if n % 10 == 0: print(f"    control {n + 1}/{len(acc['ids'])}", flush=True)
    C = pd.DataFrame(crow); C.to_csv(out / "lesion_controls.csv", index=False); cg = C.groupby("mask")
    # ---- patients
    rows = []
    for i in ids:
        m = masks[i]; truth = pat.truth[i]; other = "R" if m["side"] == "L" else "L"; pd_ = E / "results_zscore/patients" / i; ad = E / "results_zscore/asymmetry/patients" / i
        x = load(E / "sym_perf" / f"{i}_perf_sym.nii.gz").ravel(); z = load(pd_ / f"{i}_vs_CH_ALL_zscore.nii.gz").ravel()
        zai = load(ad / f"{i}_asymmetry_zscore.nii.gz"); sig = load(ad / f"{i}_asymmetry_significant.nii.gz")
        za, zb = z[m["a"]], z[m["b"]]; za, zb = za[za != 0], zb[zb != 0]; mza, mzb = (float(np.median(v)) if len(v) >= 10 else np.nan for v in (za, zb))
        cls, pred = classify_direction(mza, mzb, m["side"], other) if np.isfinite(mza) and np.isfinite(mzb) else ("none", "")
        r = dict(id=i, truth=truth, lesion_side=m["side"], label_matches_mask=int(truth == m["side"]), pathology=sub.pathology[i], path_group=path_group(sub.pathology[i]), tier=sub.reference_tier[i],
                 ez_lobe=sub.ez_lobe[i], lesion_ml=round(m["ml"], 2), mask_file=m["src"], ref_basis=m["ref_basis"], ref_top=m["ref_top"], ref_regions=";".join(m["ref_regions"]), ref_lobe=m["ref_lobe"],
                 z_lesion=mza, z_mirror=mzb, hypo_frac=float((za <= -ZT).mean()) if len(za) else np.nan, hyper_frac=float((za >= ZT).mean()) if len(za) else np.nan, rule_class_at_lesion=cls, rule_side_at_lesion=pred)
        for key in ("ai_lesion", "ai_ring"):   # lesion-vs-mirror CBF asymmetry, as a z against the same mask in controls
            v = _pair_ai(x, m["a"], m["b"]) if key == "ai_lesion" else _pair_ai(x, m["ring"], m["ringb"]); cv = cg.get_group(i)[key].dropna()
            r[key] = v; r[key + "_z"] = float((v - cv.mean()) / cv.std(ddof=1)) if len(cv) > 5 and np.isfinite(v) else np.nan
            r[key.replace("ai_", "dir_")] = "none" if not np.isfinite(r[key + "_z"]) else "hypo" if r[key + "_z"] <= -AIT else "hyper" if r[key + "_z"] >= AIT else "within control range"
        st = zai_stats(zai, sig, m); cc = cg.get_group(i); r |= st
        r |= dict(zai_frac_ctrl95=float(cc.zai_frac.quantile(0.95)), zai_frac_beyond_controls=int(st["zai_frac"] > cc.zai_frac.quantile(0.95)) if np.isfinite(st["zai_frac"]) else 0,
                  ctrl_hit=float(cc.zai_hit.mean()), ctrl_hit_near=float(cc.zai_hit_near.mean()), ctrl_top1=float((cc["rank"] == 1).mean()), ctrl_top3=float((cc["rank"] <= 3).mean()), ctrl_rule_called=float(cc.rule_class.isin(["hypo", "hyper", "mixed"]).mean()))
        labflat, pos, nlab = pair_rank(sig, m); rank = rank_at(labflat, pos, m); r |= dict(n_pairs=int(nlab), rank_pair_at_lesion=rank)
        # regions the outputs name: (a) the report's largest #4 clusters (one member per pair, 37-ROI scope), (b) regions ranked by flagged share
        scope_names = {names[l] for l in SCOPE if l in names}; cr = pd.read_csv(ad / f"{i}_asymmetry_cluster_report.csv")
        cr = cr[(cr.cluster_hemi == cr.ez_side_pred) & cr.primary_region.isin(scope_names)].sort_values("size_voxels", ascending=False); top4 = cr.primary_region.head(3).tolist()
        o4, o3 = region_ranks(zai, z); ref_b = {bare(n) for n in m["ref_regions"]}; lobe_n = {names[l]: lobe_of[l] for l in lobe_of if l in names}; side3 = [n for n in o3 if n[0] == m["side"]]
        r |= dict(named4=";".join(top4), share4_top3=";".join(o4[:3]), share3_top3=";".join(side3[:3]), rule_pred=ev.pred.get(i), rule_correct=int(ev.pred.get(i) == truth),
                  hit4_top1=int(bool(top4) and bare(top4[0]) in ref_b), hit4_top3=int(any(bare(n) in ref_b for n in top4)), hit4_lobe=int(bool(top4) and lobe_n.get(top4[0]) == m["ref_lobe"]),
                  share4_top1=int(o4[0] in ref_b), share4_hit3=int(any(n in ref_b for n in o4[:3])), ref_rank4=o4.index(bare(m["ref_top"])) + 1 if bare(m["ref_top"]) in o4 else np.nan,
                  share3_top1=int(side3[0] in m["ref_regions"]), share3_hit3=int(any(n in m["ref_regions"] for n in side3[:3])), ref_rank3=side3.index(m["ref_top"]) + 1 if m["ref_top"] in side3 else np.nan,
                  n_regions=len(o4))
        rows.append(r); print(f"    {i} {r['path_group']:13s} {m['side']} lesion z {mza:+.2f} / mirror {mzb:+.2f}  AI z {r['ai_lesion_z']:+.2f} ({r['dir_lesion']})  |zAI| frac {st['zai_frac']:.2f}  rank {rank}", flush=True)
    L = pd.DataFrame(rows); L.to_csv(out / "lesion_reference.csv", index=False)
    lesion_summary(L, out); direction_by_pathology(out); label_sensitivity(out)
    return L

def lesion_summary(L, out):
    ok = L[L.label_matches_mask == 1]; res = []
    def row(name, d):
        n = len(d); base = d.ref_top.map(lambda t: t.split("-", 1)[-1]); mode = base.value_counts()
        return dict(group=name, n=n, lesion_lower_than_mirror=int((d.ai_lesion < 0).sum()), hypo_beyond_controls=int((d.dir_lesion == "hypo").sum()), hyper_beyond_controls=int((d.dir_lesion == "hyper").sum()),
                    within_control_range=int((d.dir_lesion == "within control range").sum()), ring_hypo=int((d.dir_ring == "hypo").sum()), ring_hyper=int((d.dir_ring == "hyper").sum()),
                    rule_hypo=int((d.rule_class_at_lesion == "hypo").sum()), rule_hyper=int((d.rule_class_at_lesion == "hyper").sum()), rule_mixed=int((d.rule_class_at_lesion == "mixed").sum()), rule_subtle=int((d.rule_class_at_lesion == "subtle").sum()),
                    rule_side_at_lesion_correct=int((d.rule_side_at_lesion == d.truth).sum()), median_ai_lesion_z=round(float(d.ai_lesion_z.median()), 2),
                    zai_cluster_in_lesion=int(d.zai_hit.sum()), control_rate_same_place=round(float(d.ctrl_hit.mean()), 2), zai_frac_beyond_controls=int(d.zai_frac_beyond_controls.sum()),
                    lesion_ai_z_negative=int((d.ai_lesion_z < 0).sum()), top_pair_at_lesion=int((d.rank_pair_at_lesion == 1).sum()), top3_pair_at_lesion=int((d.rank_pair_at_lesion <= 3).sum()),
                    control_top1_same_place=round(float(d.ctrl_top1.mean()), 2), control_top3_same_place=round(float(d.ctrl_top3.mean()), 2), median_rank=float(d.rank_pair_at_lesion.median()), median_pairs=float(d.n_pairs.median()),
                    hit4_top1=int(d.hit4_top1.sum()), hit4_top3=int(d.hit4_top3.sum()), hit4_lobe=int(d.hit4_lobe.sum()), share4_top1=int(d.share4_top1.sum()), share4_hit3=int(d.share4_hit3.sum()),
                    share3_top1=int(d.share3_top1.sum()), share3_hit3=int(d.share3_hit3.sum()), median_ref_rank4=float(d.ref_rank4.median()), median_ref_rank3=float(d.ref_rank3.median()), chance_top3=round(3 / d.n_regions.iloc[0], 2) if n else np.nan,
                    baseline_region=f"{mode.index[0]} {int(d.ref_regions.map(lambda s: mode.index[0] in [x.split('-', 1)[-1] for x in s.split(';')]).sum())}/{n}" if n else "",
                    baseline_lobe=f"{d.ref_lobe.value_counts().index[0]} {int(d.ref_lobe.value_counts().iloc[0])}/{n}" if n else "", rule_correct=int(d.rule_correct.sum()))
    res.append(row("all (label side = mask side)", ok))
    for g_, d in ok.groupby("path_group"): res.append(row(g_, d))
    for g_, d in ok.groupby("tier"): res.append(row("tier: " + g_, d))
    S = pd.DataFrame(res); S.to_csv(out / "lesion_summary.csv", index=False); pd.set_option("display.width", 250); print(S.T.to_string())
    bad = L[L.label_matches_mask == 0]
    if len(bad): print("  label side differs from the mask side (kept out of the summary):", bad[["id", "truth", "lesion_side", "pathology", "mask_file"]].to_dict("records"))

def direction_by_pathology(out):
    """All labelled patients, no mask needed: with the side known, is the labelled temporal lobe the lower one (hypo
    assumption right) or the higher one, per pathology class; and how the #4 rule and its direction classes score."""
    E = ROOT / "external_chalfont"; sub = pd.read_csv(E / "metadata/subjects.csv").set_index("id")
    R = pd.read_csv(ROOT / "ez_analysis_mdt/v2/chalfont/R_patients.csv"); R = R[R.ez.isin(["L", "R"])].set_index("id")
    ev = pd.read_csv(E / "results_zscore/lateralization/eval_per_patient.csv"); ev = ev[(ev.tier == "clinical") & (ev.scope == "37roi") & (ev.rule == "direction")].set_index("patient")
    rows = []
    for i, r in R.iterrows():
        cr = pd.read_csv(E / "results_zscore/asymmetry/patients" / i / f"{i}_asymmetry_cluster_report.csv"); cr = cr[cr.cluster_hemi == cr.ez_side_pred]
        vol = cr.groupby("direction_class").size_voxels.sum(); dev = vol.reindex(["hypo", "hyper"]).fillna(0)
        rows.append(dict(id=i, truth=r.ez, path_group=path_group(sub.pathology[i]), label_side_lower=int((r.R_temporal < 0) == (r.ez == "L")), regional_class=r.R_direction_class, offset_z=r.global_offset_z,
                         rule_correct=int(ev.pred.get(i) == r.ez), hypo_vox=int(dev["hypo"]), hyper_vox=int(dev["hyper"]), subtle_vox=int(vol.get("subtle", 0)),
                         dominant_class="hyper" if dev["hyper"] > dev["hypo"] else "hypo" if dev["hypo"] > 0 else "subtle only"))
    P = pd.DataFrame(rows); P.to_csv(out / "direction_per_patient.csv", index=False)
    agg = lambda d: dict(n=len(d), label_side_lower=int(d.label_side_lower.sum()), rule_correct=int(d.rule_correct.sum()), hyper_dominant=int((d.dominant_class == "hyper").sum()),
                         hypo_dominant=int((d.dominant_class == "hypo").sum()), subtle_only=int((d.dominant_class == "subtle only").sum()), median_offset_z=round(float(d.offset_z.median()), 2))
    T = pd.DataFrame([dict(group="all", **agg(P))] + [dict(group=g_, **agg(d)) for g_, d in P.groupby("path_group")] + [dict(group="rule class: " + g_, **agg(d)) for g_, d in P.groupby("dominant_class")])
    T.to_csv(out / "direction_by_pathology.csv", index=False); print(T.to_string()); return T


# Reference sides contradicted by two records that do not use ASL (the hand-drawn lesion mask and the recruitment-log text).
# The pre-specified reference is NOT changed: the analyses keep the recorded side and this table reports what moves if it is read otherwise.
LABEL_REVIEW = {"D062": "L"}   # recorded R ('Side' column); mask = left hippocampus, log = 'Left hippocampal atrophy and sclerosis', FIRST L 1759 vs R 2755 mm3
SENS_METHODS = [("rule", "Primary rule (clinical tier)"), ("zfirst", "Z-first regional index"), ("zfirst_cal", "  calibrated at 5 % FP"), ("zfirst_flow", "Z-first regional index, flow map"),
                ("sequential_zfirst", "Volume where calibrated, else z-first index"),
                ("regional_z", "Regional normative z, temporal"), ("regional_z_cal", "  calibrated at 5 % FP"), ("regional_z_flow", "Regional normative z, flow map"),
                ("voxel_mass", "Smoothed voxel hypoperfused mass"), ("perfz", "Perfusion z (#3), hypoperfused volume"), ("hipp_volume", "Hippocampal volume asymmetry"),
                ("hipp_volume_cal", "  calibrated at 5 % FP"), ("sequential", "Volume where calibrated, else flow z")]

def label_sensitivity(out):
    """Every external per-patient call is label-free (maps + control thresholds), so the effect of a reference side is a re-scoring:
    counts, per-side sensitivity, balanced accuracy, Wilson interval and AUC, as recorded and with LABEL_REVIEW applied. Statistics whose
    fitting used the labels (nested leave-one-out, logistic models, Youden cut-offs) are not covered."""
    from scipy.stats import mannwhitneyu
    c = pd.read_csv(ROOT / "ez_analysis_mdt/misdetected/chalfont/cases.csv").set_index("id"); c = c[c.ref.isin(["L", "R"])]; rows = []
    for tag, ref in (("as recorded", c.ref), ("review applied", c.ref.where(~c.index.isin(list(LABEL_REVIEW)), c.index.map(lambda i: LABEL_REVIEW.get(i))))):
        nL, nR = int((ref == "L").sum()), int((ref == "R").sum())
        for m, name in SENS_METHODS:
            p = c[m]; called = p.isin(["L", "R"]); ok = p == ref; sL, sR = ok[ref == "L"].mean(), ok[ref == "R"].mean(); lo, hi = wilson(int(ok.sum()), len(c)); auc = np.nan
            if m + "_stat" in c.columns and c[m + "_stat"].notna().all():   # stat < 0 calls left: AUC = P(stat of a right-sided patient > stat of a left-sided one)
                st = c[m + "_stat"]; auc = mannwhitneyu(st[ref == "R"], st[ref == "L"]).statistic / (nL * nR)
            rows.append(dict(labels=tag, method=name, key=m, n=len(c), nL=nL, nR=nR, called=int(called.sum()), right=int(ok.sum()), sens_L=round(float(sL), 3), sens_R=round(float(sR), 3),
                             balanced_accuracy=round(float((sL + sR) / 2), 3), wilson_lo=round(lo, 3), wilson_hi=round(hi, 3), auc=round(float(auc), 3) if np.isfinite(auc) else np.nan,
                             majority_baseline=f"{max(nL, nR)}/{len(c)}"))
    T = pd.DataFrame(rows); T.to_csv(out / "label_sensitivity.csv", index=False)
    w = T.pivot(index="key", columns="labels", values=["right", "balanced_accuracy", "auc"]).reindex([m for m, _ in SENS_METHODS]); pd.set_option("display.width", 250); print(w.to_string())
    d = (w["balanced_accuracy"]["review applied"] - w["balanced_accuracy"]["as recorded"]); a = (w["auc"]["review applied"] - w["auc"]["as recorded"]).dropna()
    print(f"  label review {LABEL_REVIEW}: right-side count +{int((w['right']['review applied'] - w['right']['as recorded']).min())} to +{int((w['right']['review applied'] - w['right']['as recorded']).max())}, "
          f"balanced accuracy {d.min():+.3f} to {d.max():+.3f}, AUC {a.min():+.3f} to {a.max():+.3f}")
    return T

# In-house cohort: no lesion masks, no electrode coordinates. The region-level reference is the structure named in the
# clinical record (thesis Table 11 MRI finding, Table 14 invasive result), read from the private Dataset/reference_sources.csv.
REGION_WORDS = [  # words in the record -> region pairs of the 37-ROI scope (scripts/v2/analyze_v2.py::PAIRS names)
    (r"fusiform|collateral sulcus", ["ctx7"]), (r"collateral sulcus|parahippocamp", ["ctx16"]), (r"hippocamp|\bhs\b|mesial temporal", ["hippocampus"]),
    (r"amygdala|mesial temporal", ["amygdala"]), (r"entorhinal", ["ctx6"]), (r"temporal pole", ["ctx33"]), (r"post-?central", ["ctx22"]),
    (r"supramarginal|parietal opercul", ["ctx31"]), (r"superior r? ?temporal", ["ctx30"])]
IN_BANDS = {"FM_20_39": ["P013", "P015", "P016", "P017", "P019", "P020", "P026", "P028", "P029", "P030"], "FM_40_59": ["P018", "P021", "P022", "P023", "P024", "P027"], "FM_60_79": ["P025"]}

def inhouse_region_reference(out):
    import re
    sys.path.insert(0, str(ROOT / "scripts/v2")); from analyze_v2 import PAIRS, li_vector, load_roi, zscore_frame
    from importlib import import_module
    names = import_module("02_compute_zai").REGION_NAMES; pair_name = {n: names[l].split("-", 1)[1] for l, _, n in PAIRS}
    feat = ROOT / "v2_features/inhouse"; src = pd.read_csv(ROOT / "Dataset/reference_sources.csv").set_index("id"); uni = set(get_unilateral_patients()); rows = []
    for band, pats in IN_BANDS.items():
        cids = sorted(d.name for d in (ROOT / "DatasetControls" / band).iterdir() if d.is_dir() and (feat / f"{d.name}_roi.json").exists())
        ctrl = pd.DataFrame([li_vector(load_roi(feat, c)) for c in cids], index=cids)
        loo = pd.DataFrame([zscore_frame(ctrl, ctrl.loc[c], loo_index=c) for c in cids], index=cids)
        for p in pats:
            if p not in uni: continue
            side = EZ_GROUND_TRUTH[p]["ez"]; z = zscore_frame(ctrl, pd.Series(li_vector(load_roi(feat, p)))); toward = -z if side == "L" else z   # > 0: labelled side lower than its mirror
            rec = str(src.source[p]).split("Table 12")[0].lower() + " | " + str(src.invasive_detail[p]).lower()   # MRI + EEG + invasive text, not the thesis's own ASL reading
            struct = " | ".join(t for t in re.split(r"[|.;]", rec) if not re.search(r"\bemu\b|(?<!stereo-)\beeg\b|neuropsych|\bmeg\b|spikes|seizure|interictal", t))   # structural / invasive statements only
            ref = sorted({n for pat_, ns in REGION_WORDS if re.search(pat_, struct) for n in ns}); order = toward.abs().sort_values(ascending=False).index.tolist()
            base = dict(id=p, truth=side, tier=src.tier[p], band=band, reference_regions=";".join(pair_name[n] for n in ref) or "lobe only (no structure named)",
                        most_asymmetric_region=pair_name[order[0]], most_asymmetric_z=round(float(z[order[0]]), 2))
            if not ref: rows.append(base | dict(region="", z_li=np.nan, label_side="", beyond_controls=0, rank_of_37=np.nan, control_rate=np.nan)); continue
            for n in ref:
                rows.append(base | dict(region=pair_name[n], z_li=round(float(z[n]), 2), label_side="lower (hypo)" if toward[n] > 0 else "higher (hyper)", beyond_controls=int(abs(z[n]) >= AIT),
                                        rank_of_37=order.index(n) + 1, control_rate=round(float((loo[n].abs() >= AIT).mean()), 3)))
    R = pd.DataFrame(rows); R.to_csv(out / "region_reference.csv", index=False); pd.set_option("display.width", 250); print(R.to_string())
    d = R[R.region != ""]; print(f"  named structure: {d.id.nunique()} of {R.id.nunique()} unilateral patients; region-pairs {len(d)}: label side lower {int((d.label_side == 'lower (hypo)').sum())}, "
                                 f"beyond the control range {int(d.beyond_controls.sum())}, among the 3 most asymmetric of 37 {int((d.rank_of_37 <= 3).sum())}")
    return R


# ---------------------------------------------------------------------------------------------------------------------
# Region-level localization (2026-12-02): the 37 region pairs instead of 4 lobes. A region reference exists for a patient when
# (a) a drawn lesion lies on the reference side (regions covering >= 10 % of the mask), or (b) the clinical record names a structure
# (REGION_SETS). Lobe words ("temporal", "frontal", "posterior temporal", "posterior quadrant") name no region and give no reference.
REGION_SETS = REGION_WORDS + [
    (r"temporal \??mesial", ["hippocampus", "amygdala"]), (r"neocortical", ["ctx30", "ctx15", "ctx9"]), (r"orbitofrontal", ["ctx12", "ctx14"]),
    (r"\bsfg\b|superior frontal", ["ctx28"]), (r"\bsma\b", ["ctx28", "ctx17"]), (r"\bmfg\b|middle frontal", ["ctx27", "ctx3"]),
    (r"\bifg\b|inferior frontal", ["ctx18", "ctx19", "ctx20"]), (r"mesial frontal", ["ctx28", "ctx17", "ctx2", "ctx26", "ctx14"]),
    (r"precentral", ["ctx24"]), (r"insul", ["ctx35"])]
SEEG_ODS = Path("/home/amin/multimodal/chalfont/data14/baris/epimrneg/retrospective_SEEG_agreement.ods")

def read_ods_sheet(path, sheet):
    """Rows of one sheet of an .ods workbook as lists of strings (standard library only)."""
    import re, zipfile
    x = zipfile.ZipFile(path).read("content.xml").decode("utf8"); body = re.search(r'<table:table table:name="%s".*?</table:table>' % re.escape(sheet), x, flags=re.S).group(0); rows = []
    for r in re.findall(r"<table:table-row.*?</table:table-row>", body, flags=re.S):
        row = []
        for m in re.finditer(r"<table:table-cell([^>]*?)(/>|>(.*?)</table:table-cell>)", r, flags=re.S):
            rep = re.search(r'number-columns-repeated="(\d+)"', m.group(1)); t = re.sub(r"<[^>]+>", "", m.group(3) or "").replace("&gt;", ">").replace("&amp;", "&").strip()
            row += [t] * (min(int(rep.group(1)), 40) if rep else 1)
        rows.append(row)
    return rows

def words_to_pairs(text):
    import re
    t = str(text).lower(); return sorted({n for pat_, ns in REGION_SETS if re.search(pat_, t) for n in ns})

def region_localization(dataset, out, reuse=False, flow=False):
    """Which of the 37 region pairs does each analysis point at, and is it a region of the reference? Scores per pair:
    report   = the 06_ report's largest clusters (one member per mirrored pair), as printed
    share4   = share of the region's voxels with |zAI| >= 1.96 (analysis #4); share4_z = that share against the controls (Chalfont)
    share3   = share with z_CBF <= -2 on the reference side (analysis #3);   share3_z = against the controls (Chalfont)
    li_abs   = |regional normative z_LI| (analysis #1 against controls); li_side = z_LI towards the reference side (that side lower)
    A hit is a region of the reference among the top 1 / top 3; chance follows from the size of the reference set, and on Chalfont the
    same ranking on the 66 leave-one-out controls gives the rate at which that place is named without a lesion."""
    import re
    from math import comb
    from importlib import import_module
    sys.path.insert(0, str(ROOT / "scripts/v2")); from analyze_v2 import PAIRS, li_vector, load_roi, zscore_frame
    names = import_module("02_compute_zai").REGION_NAMES; pname = {n: names[l].split("-", 1)[1] for l, _, n in PAIRS}; keys = [n for _, _, n in PAIRS]; byname = {v: k for k, v in pname.items()}
    load = lambda f: nib.load(str(f)).get_fdata(dtype=np.float32)
    def shares(zai, z, ridx):
        r4, r3, h3 = {}, {}, {}
        for l, r, n in PAIRS:
            if l not in ridx: continue
            v = np.abs(zai[ridx[l]]); v = v[v != 0]; r4[n] = float((v >= AIT).mean()) if len(v) else np.nan
            for lab, sd in ((l, "L"), (r, "R")):
                w = z[ridx[lab]]; w = w[w != 0]; r3[f"{n}_{sd}"] = float((w <= -ZT).mean()) if len(w) else np.nan; h3[f"{n}_{sd}"] = float((w >= ZT).mean()) if len(w) else np.nan
        return r4, r3, h3
    def frow(i, kind, b, r4, r3, h3):
        return dict(id=i, kind=kind, band=b, **{f"s4_{k}": v for k, v in r4.items()}, **{f"s3_{k}": v for k, v in r3.items()}, **{f"h3_{k}": v for k, v in h3.items()})
    # flow=True: the external cohort's plain Flow map (eASL_Flow) instead of the TC map; references and labels from the TC run's folder
    feat_dir = ROOT / "v2_features" / (dataset + ("_flow" if flow else "")); src_dir = out
    if flow: out = out.parent / "chalfont_flow"; out.mkdir(parents=True, exist_ok=True)
    cache = out / "region_features.csv"; RES = "results_zscore_flow" if flow else "results_zscore"; PERF = "perfflow_sym" if flow else "perf_sym"
    if dataset == "chalfont":
        E = ROOT / "external_chalfont"; sub = pd.read_csv(E / "metadata/subjects.csv").set_index("id"); pat0 = pd.read_csv(src_dir / "subjects.csv"); pat0 = pat0[(pat0.kind == "patient") & pat0.truth.isin(["L", "R"])].set_index("id")
        truth = pat0.truth.to_dict(); acc = np.load(E / RES / "asymmetry/groups/CH_ALL/loo_accumulators.npz"); ctrl = {"CH_ALL": [str(c) for c in acc["ids"]]}
        allp = sorted(d.name for d in (E / RES / "patients").iterdir() if d.is_dir()); band = {p: "CH_ALL" for p in allp}
        res = E / RES; parcs = {"CH_ALL": E / "atlas/consensus_parcellation_sym.nii.gz"}
    else:
        truth = {p: EZ_GROUND_TRUTH[p]["ez"] for p in get_unilateral_patients()}; allp = sorted(p for ps in IN_BANDS.values() for p in ps); band = {p: b for b, ps in IN_BANDS.items() for p in ps}; res = ROOT / "results_zscore"
        ctrl = {b: sorted(d.name for d in (ROOT / "DatasetControls" / b).iterdir() if d.is_dir() and (feat_dir / f"{d.name}_roi.json").exists()) for b in IN_BANDS}
        parcs = {b: ROOT / "results_zscore/groups" / b / "consensus_parcellation.nii.gz" for b in IN_BANDS}
    # ---- per-subject region features (cached: the maps are read once)
    if reuse and cache.exists(): F = pd.read_csv(cache).set_index("id")
    else:
        rows = []
        for b, pf in parcs.items():
            pflat = nib.load(str(pf)).get_fdata().astype(np.int32).ravel(); ridx = {lab: np.flatnonzero(pflat == lab) for l, r, _ in PAIRS for lab in (l, r)}; ridx = {k: v for k, v in ridx.items() if len(v)}
            for p in sorted(q for q in allp if band[q] == b):                 # every patient with maps (bilateral / unclear too: label-free report)
                zf = sorted((res / "patients" / p).glob(f"{p}_vs_*_zscore.nii.gz"))[0]
                rows.append(frow(p, "patient", b, *shares(load(res / "asymmetry/patients" / p / f"{p}_asymmetry_zscore.nii.gz").ravel(), load(zf).ravel(), ridx))); print("   ", p, flush=True)
            if dataset == "chalfont":      # the same shares on the leave-one-out control maps (asymmetry z from the pseudo-control run, perfusion z from the accumulators)
                A = (acc["Sp"].ravel(), acc["SSp"].ravel(), acc["Cp"].ravel()); allv = np.unique(np.concatenate(list(ridx.values()))); pos = {lab: np.searchsorted(allv, v) for lab, v in ridx.items()}
                Sv, SSv, Cv = (a[allv] for a in A)
                for n_, c in enumerate(ctrl[b]):
                    x = load(E / "sym_perf" / f"{c}_{PERF}.nii.gz").ravel()[allv].astype(np.float64); nn = Cv - 1; okv = (nn >= 2) & (x > 0); zl = np.zeros(len(allv), np.float32)
                    mean = (Sv[okv] - x[okv]) / nn[okv]; var = (SSv[okv] - x[okv] ** 2 - nn[okv] * mean ** 2) / (nn[okv] - 1); zl[okv] = np.clip((x[okv] - mean) / np.maximum(np.sqrt(np.maximum(var, 0)), 0.01), -20, 20)
                    zai = load(res / "asymmetry/pseudo_controls" / c / f"{c}_asymmetry_zscore.nii.gz").ravel(); zfull = np.zeros(len(pflat), np.float32); zfull[allv] = zl
                    rows.append(frow(c, "control", b, *shares(zai, zfull, ridx)))
                    if n_ % 10 == 0: print(f"    control {n_ + 1}/{len(ctrl[b])}", flush=True)
            else:                          # in-house controls: perfusion z leave-one-out from the band accumulators (no control asymmetry maps exist)
                cids = sorted(d.name for d in (ROOT / "DatasetControls" / b).iterdir() if d.is_dir())
                S_, SS_, C_ = build_inhouse_accumulators(b, cids, ROOT / "results_zscore/groups" / b / "perf_loo_accumulators.npz"); S_, SS_, C_ = S_.ravel(), SS_.ravel(), C_.ravel(); nozai = np.zeros(len(pflat), np.float32)
                for n_, c in enumerate(cids):
                    x = load(ROOT / "symreg/sym_perf" / f"{c}_perf_sym.nii.gz").ravel().astype(np.float64); z_, _ = loo_z(x, S_, SS_, C_)
                    rows.append(frow(c, "control", b, *shares(nozai, z_.astype(np.float32), ridx)))
                    if n_ % 10 == 0: print(f"    control {b} {n_ + 1}/{len(cids)}", flush=True)
        F = pd.DataFrame(rows).set_index("id"); F.reset_index().to_csv(cache, index=False)
    # regional z_LI against the band's controls (leave-one-out for the controls themselves)
    LI = {}
    for b, cids in ctrl.items():
        C = pd.DataFrame([li_vector(load_roi(feat_dir, c)) for c in cids], index=cids)
        for c in cids: LI[c] = zscore_frame(C, C.loc[c], loo_index=c)
        for p in (q for q in allp if band[q] == b and (feat_dir / f"{q}_roi.json").exists()): LI[p] = zscore_frame(C, pd.Series(li_vector(load_roi(feat_dir, p))))
    # ---- reference regions
    ref = {}
    if dataset == "chalfont":
        Ls = pd.read_csv(src_dir / "lesion_reference.csv").set_index("id") if (src_dir / "lesion_reference.csv").exists() else pd.DataFrame()
        s2 = read_ods_sheet(SEEG_ODS, "Sheet2"); col = s2[0].index("Localisation"); loc = {r[0]: r[col] for r in s2[1:] if r and len(r) > col}; log = {r[0]: r[1] for r in read_ods_sheet(SEEG_ODS, "Sheet3")[1:] if len(r) > 1}
        for p in truth:
            if p in LABEL_REVIEW: continue                                   # reference side under review
            if p in Ls.index and Ls.label_matches_mask[p] == 1:
                ref[p] = ("drawn lesion", sorted({byname[x.split("-", 1)[1]] for x in Ls.ref_regions[p].split(";") if x.split("-", 1)[-1] in byname}), Ls.ref_regions[p])
            else:
                srcs = [t for t in (loc.get(p, ""), log.get(p, "")) if words_to_pairs(t)]; text = " | ".join(t for t in (loc.get(p, ""), log.get(p, "")) if t); k = words_to_pairs(" | ".join(srcs))
                if k: ref[p] = ("record, tentative" if all("?" in t for t in srcs) else "record", k, text)      # tentative: every statement naming a structure carries a question mark
    else:
        src = pd.read_csv(ROOT / "Dataset/reference_sources.csv").set_index("id")
        for p in truth:
            rec = str(src.source[p]).split("Table 12")[0].lower() + " | " + str(src.invasive_detail[p]).lower()
            # structural / invasive statements only; gliosis and white-matter hyperintensities are incidental, not the presumed focus (P016, P024)
            struct = " | ".join(t for t in re.split(r"[|.;,]", rec) if not re.search(r"\bemu\b|(?<!stereo-)\beeg\b|neuropsych|\bmeg\b|spikes|seizure|interictal|gliosis|hyperintensit", t)); k = words_to_pairs(struct)
            if k: ref[p] = ("record", k, struct.strip()[:160])
    # ---- rankings
    # Calibrated rankings (2026-12-02, after the failure analysis in METHODS_AUDIT section 18): each region is scored by the empirical
    # percentile of its share among the band's controls (a Gaussian z of a thresholded share over-rewards small regions), and the thalamus is
    # not a candidate focus (its hypoperfusion is a remote effect of the focus; Choi 2003). Hyper-aware: the larger of the hypo and hyper
    # percentiles. Atrophy override (external only, FIRST volumes): a hippocampus or amygdala smaller than the control 95th percentile goes first.
    VOL = pd.read_csv(ROOT / "ez_analysis_mdt/audit/first_chalfont/volume_ai.csv").set_index("id") if dataset == "chalfont" else None
    def pctl(col, i, b):
        C = F[(F.kind == "control") & (F.band == b)][col].drop(index=i, errors="ignore").dropna(); x = F.at[i, col] if col in F.columns else np.nan
        return np.nan if (pd.isna(x) or len(C) < 10) else float((C < x).mean() + 0.5 * (C == x).mean())
    def atrophy_first(i, side):
        if VOL is None or i not in VOL.index: return []
        Cv = VOL[VOL.group == "control"].drop(index=i, errors="ignore"); out = []
        for k, col in (("hippocampus", "hipp_ai"), ("amygdala", "amyg_ai")):
            a = VOL.at[i, col] * (-1 if side == "L" else 1); ca = Cv[col] * (-1 if side == "L" else 1)   # larger = that side smaller
            if a > ca.quantile(0.95): out.append((a - ca.mean()) / ca.std(ddof=1))
            else: out.append(None)
        return [k for k, v in sorted(zip(("hippocampus", "amygdala"), out), key=lambda t: -(t[1] or -1e9)) if v is not None]
    def rankings(i, side, cal):
        f = F.loc[i]; li = LI[i]; R = {}; b = F.at[i, "band"]
        s4 = pd.Series({k: f.get(f"s4_{k}", np.nan) for k in keys}); s3 = pd.Series({k: f.get(f"s3_{k}_{side}", np.nan) for k in keys})
        R["share4"] = s4; R["share3"] = s3; R["li_abs"] = li.abs(); R["li_side"] = -li if side == "L" else li
        if cal is not None:
            c4, c3 = cal; R["share4_z"] = (s4 - c4[0]) / c4[1]; R["share3_z"] = (s3 - c3[side][0]) / c3[side][1]
        cand = [k for k in keys if k != "thalamus"]
        p3 = pd.Series({k: pctl(f"s3_{k}_{side}", i, b) for k in cand}); h3 = pd.Series({k: pctl(f"h3_{k}_{side}", i, b) for k in cand})
        R["hypo_pct"] = p3; R["hypohyper_pct"] = pd.concat([p3, h3], axis=1).max(axis=1)
        out = {m: v.dropna().sort_values(ascending=False).index.tolist() for m, v in R.items()}
        if VOL is not None:
            first = atrophy_first(i, side); out["hypo_pct_atrophy"] = first + [k for k in out["hypo_pct"] if k not in first]
        return out
    def calib(b, drop=None):
        if dataset != "chalfont": return None
        C = F[(F.kind == "control") & (F.band == b)]; C = C.drop(index=drop) if drop is not None else C
        c4 = (pd.Series({k: C[f"s4_{k}"].mean() for k in keys}), pd.Series({k: C[f"s4_{k}"].std(ddof=1) for k in keys}).clip(lower=1e-3))
        c3 = {sd: (pd.Series({k: C[f"s3_{k}_{sd}"].mean() for k in keys}), pd.Series({k: C[f"s3_{k}_{sd}"].std(ddof=1) for k in keys}).clip(lower=1e-3)) for sd in "LR"}
        return c4, c3
    METHODS = [("report", "report: largest clusters"), ("share4", "#4 flagged share"), ("share4_z", "#4 flagged share vs controls"), ("share3", "#3 hypoperfused share, reference side"),
               ("share3_z", "#3 hypoperfused share vs controls"), ("li_abs", "regional z_LI, |z|"), ("li_side", "regional z_LI, towards the reference side"),
               ("hypo_pct", "calibrated: hypoperfused share, control percentile, no thalamus"), ("hypohyper_pct", "calibrated, hypo or hyper (larger percentile)"),
               ("hypo_pct_atrophy", "calibrated + atrophy beyond controls first")]
    scope_names = {names[l] for l in SCOPE if l in names}; rows, per = [], []; cal_all = {b: calib(b) for b in parcs}
    ctrl_rank = {}                                                           # each control ranked with the other controls of its band as reference
    for c in F[F.kind == "control"].index:
        cc = calib(F.at[c, "band"], drop=c); ctrl_rank[c] = {sd: rankings(c, sd, cc) for sd in "LR"}
        if dataset != "chalfont":
            for sd in "LR":                                                  # no in-house control asymmetry maps: no control rate for #4
                for m_ in ("li_abs", "li_side", "share4"): ctrl_rank[c][sd].pop(m_, None)
    for p, side in sorted(truth.items()):
        rk = rankings(p, side, cal_all[band[p]])
        cr = pd.read_csv(res / "asymmetry/patients" / p / f"{p}_asymmetry_cluster_report.csv"); cr = cr[(cr.cluster_hemi == cr.ez_side_pred) & cr.primary_region.isin(scope_names)].sort_values("size_voxels", ascending=False)
        rk["report"] = list(dict.fromkeys(byname[x.split("-", 1)[1]] for x in cr.primary_region if x.split("-", 1)[1] in byname))
        tier, rset, text = ref.get(p, ("none", [], "")); row = dict(id=p, truth=side, reference=tier, reference_regions=";".join(pname[k] for k in rset), reference_text=text)
        for m, _ in METHODS:
            if m in rk: row[f"{m}_top3"] = ";".join(pname[k] for k in rk[m][:3])
        # what each named region shows (calibrated ranking): hypo or hyper, by the larger control percentile of the two shares
        for m in ("hypo_pct", "hypo_pct_atrophy"):
            if m in rk:
                det = []
                for k in rk[m][:3]:
                    if k in atrophy_first(p, side) and m == "hypo_pct_atrophy": det.append(f"{pname[k]} (atrophy beyond controls)"); continue
                    ph, pr = pctl(f"s3_{k}_{side}", p, band[p]), pctl(f"h3_{k}_{side}", p, band[p])
                    det.append(f"{pname[k]} ({'hypo' if (ph or 0) >= (pr or 0) else 'hyper'}, control percentile {100 * max(ph or 0, pr or 0):.0f})")
                row[f"{m}_detail"] = "; ".join(det)
        per.append(row)
        if not rset: continue
        k_ = len(rset); ch1 = k_ / 37; ch3 = 1 - comb(37 - k_, 3) / comb(37, 3)
        for m, label in METHODS:
            if m not in rk: continue
            order = rk[m]; pos = [order.index(k) + 1 for k in rset if k in order]; best = min(pos) if pos else np.nan
            r = dict(id=p, reference=tier, method=m, label=label, n_ref=k_, best_rank=best, top1=int(best == 1), top3=int(best <= 3), chance_top1=ch1, chance_top3=ch3, ctrl_top1=np.nan, ctrl_top3=np.nan)
            pool = [cr_ for c_, cr_ in ctrl_rank.items() if F.at[c_, "band"] == band[p] and m in cr_[side]]
            if pool and m != "report":
                cb = [min([cr_[side][m].index(k) + 1 for k in rset if k in cr_[side][m]] or [99]) for cr_ in pool]; r["ctrl_top1"] = float(np.mean([x == 1 for x in cb])); r["ctrl_top3"] = float(np.mean([x <= 3 for x in cb]))
            rows.append(r)
    P = pd.DataFrame(per); P.to_csv(out / "region_localization_per_patient.csv", index=False); H = pd.DataFrame(rows)
    # ---- label-free ranking for the clinical report: both sides, every patient with maps (the side is not known in advance)
    rep_rows = []
    for p in allp:
        if p not in F.index or p not in LI: continue
        for sd in "LR":
            rk = rankings(p, sd, cal_all[band[p]])
            for m in ("hypo_pct", "hypo_pct_atrophy"):
                if m not in rk: continue
                af = atrophy_first(p, sd) if m == "hypo_pct_atrophy" else []
                for n_, k in enumerate(rk[m][:3], 1):
                    ph, pr = pctl(f"s3_{k}_{sd}", p, band[p]), pctl(f"h3_{k}_{sd}", p, band[p])
                    rep_rows.append(dict(id=p, side=sd, method=m, rank=n_, region=pname[k], evidence="atrophy beyond controls" if k in af else ("hypo" if (ph or 0) >= (pr or 0) else "hyper"),
                                         control_percentile=round(100 * max(ph or 0, pr or 0), 1)))
    pd.DataFrame(rep_rows).to_csv(out / "region_ranking_report.csv", index=False)
    # ---- failure diagnosis (why the uncalibrated rankings miss): signal ceiling at the reference region, what outranks it, and which
    # regions win in healthy controls (a well-calibrated ranking spreads the controls' first region over many regions)
    diag = []
    for p in sorted(ref):
        side = truth[p]; rset = ref[p][1]; b = band[p]; old = rankings(p, side, cal_all[b]).get("share3_z") or rankings(p, side, cal_all[b])["share3"]
        pc = {k: pctl(f"s3_{k}_{side}", p, b) for k in rset}; best = max(pc, key=lambda k: -1 if pd.isna(pc[k]) else pc[k])
        above = old[: min([old.index(k) for k in rset if k in old] or [len(old)])]
        diag.append(dict(id=p, reference=ref[p][0], reference_regions=";".join(pname[k] for k in rset), best_reference_percentile=pc[best],
                         reference_beyond_control_95=int((pc[best] or 0) > 0.95), outranked_by_thalamus=int("thalamus" in above),
                         regions_above_reference=";".join(pname[k] for k in above[:5])))
    D = pd.DataFrame(diag); D.to_csv(out / "region_localization_diagnosis.csv", index=False)
    cfirst = {m: pd.Series([ctrl_rank[c][sd][m][0] for c in ctrl_rank for sd in "LR" if m in ctrl_rank[c][sd] and ctrl_rank[c][sd][m]]).map(pname).value_counts()
              for m in ("share3_z", "share3", "hypo_pct") if any(m in ctrl_rank[c]["L"] for c in ctrl_rank)}
    pd.DataFrame([dict(method=m, n_rankings=int(v.sum()), most_frequent_first=v.index[0], its_share=round(v.iloc[0] / v.sum(), 3), distinct_first_regions=len(v)) for m, v in cfirst.items()]).to_csv(out / "region_localization_control_first.csv", index=False)
    print(f"  diagnosis: reference region beyond the control 95th percentile in {int(D.reference_beyond_control_95.sum())}/{len(D)}; thalamus above the reference (share3_z) in {int(D.outranked_by_thalamus.sum())};",
          {m: f"{v.index[0]} {v.iloc[0]}/{int(v.sum())}" for m, v in cfirst.items()})
    # baseline: always name the most frequent reference region of the cohort (the region-level analogue of 'always temporal')
    freq = pd.Series([k for p in ref for k in ref[p][1]]).value_counts(); top = freq.index[0]; METHODS.append(("baseline", f"always '{pname[top].lower()}'"))
    H = pd.concat([H, pd.DataFrame([dict(id=p, reference=ref[p][0], method="baseline", label=f"always '{pname[top].lower()}'", n_ref=len(ref[p][1]), best_rank=1 if top in ref[p][1] else np.nan, top1=int(top in ref[p][1]),
                                         top3=int(top in ref[p][1]), chance_top1=len(ref[p][1]) / 37, chance_top3=1 - comb(37 - len(ref[p][1]), 3) / comb(37, 3), ctrl_top1=np.nan, ctrl_top3=np.nan) for p in sorted(ref)])], ignore_index=True)
    H.to_csv(out / "region_localization_hits.csv", index=False)
    from scipy.stats import binomtest
    summ = []
    hip = {p for p in ref if "hippocampus" in ref[p][1]}
    # development set = drawn lesions (where the calibrated rankings were chosen); test = references the choice never saw (record, in-house)
    H["set"] = np.where(H.reference == "drawn lesion", "development", "test")
    for tier in ["all with a region reference", "development (drawn lesions)", "test (record references)", "reference includes the hippocampus", "reference outside the hippocampus"] + sorted(H.reference.unique()):
        d0 = (H if tier.startswith("all") else H[H.set == "development"] if tier.startswith("development") else H[H.set == "test"] if tier.startswith("test") else
              H[H.id.isin(hip)] if "includes" in tier else H[~H.id.isin(hip)] if "outside" in tier else H[H.reference == tier])
        for m, label in METHODS:
            d = d0[d0.method == m]
            if not len(d): continue
            null3 = d.ctrl_top3.mean() if d.ctrl_top3.notna().any() else d.chance_top3.mean()
            summ.append(dict(dataset=dataset, reference=tier, method=label, key=m, n=len(d), top1=int(d.top1.sum()), top3=int(d.top3.sum()), median_rank=float(d.best_rank.median()), chance_top1=round(d.chance_top1.mean(), 3),
                             chance_top3=round(d.chance_top3.mean(), 3), control_top1=round(d.ctrl_top1.mean(), 3) if d.ctrl_top1.notna().any() else np.nan, control_top3=round(d.ctrl_top3.mean(), 3) if d.ctrl_top3.notna().any() else np.nan,
                             p_top3=round(binomtest(int(d.top3.sum()), len(d), float(null3), alternative="greater").pvalue, 4), median_ref_size=float(d.n_ref.median())))
    S = pd.DataFrame(summ); S.to_csv(out / "region_localization.csv", index=False); pd.set_option("display.width", 260); print(S.drop(columns=["dataset", "key"]).to_string())
    n_ref = P[P.reference != "none"]; print(f"  region reference: {len(n_ref)} of {len(P)} unilateral patients ({n_ref.reference.value_counts().to_dict()}); most frequent reference region:",
                                            pd.Series([x for s_ in n_ref.reference_regions for x in s_.split(';')]).value_counts().head(3).to_dict())
    return S

def region_atlas(dataset, out):
    """Where in the brain the perfusion asymmetry occurs (2026-12-07). For each of the 37 region pairs and each unilateral
    patient: is the region's hypoperfused share (#3 voxels at z <= -2) beyond the 95th percentile of the same band's controls,
    on the EZ side (ipsilateral) and on the other side (contralateral)? Same for the hyperperfused share (z >= +2).
    Controls: each control against the other controls of its band (leave-one-out), giving the empirical false-positive rate of
    the same test per region. Ipsilateral minus contralateral = the region's lateralizing value; exact McNemar test on the
    discordant patients. Strata: HS, other lesion, MRI-negative (external); lesional / MRI-negative (in-house). Drawn lesions
    (external, 44): how often each region holds the lesion. Inputs: region_features.csv (region_localization cache),
    ez_analysis_mdt/misdetected/<dataset>/cases.csv (reference side, group). Output: region_atlas.csv, region_atlas_strata.csv."""
    from scipy.stats import binomtest
    sys.path.insert(0, str(ROOT / "scripts/v2")); from analyze_v2 import PAIRS
    from importlib import import_module
    names = import_module("02_compute_zai").REGION_NAMES
    pname = {n: names[l].split("-", 1)[1] for l, _, n in PAIRS}
    lobe = {n: next((k for k, v in LOBE_CTX.items() if int(n[3:]) in v), "") if n.startswith("ctx") else ("thalamus" if n == "thalamus" else "temporal") for _, _, n in PAIRS}
    F = pd.read_csv(out / "region_features.csv").set_index("id")
    C = pd.read_csv(ROOT / f"ez_analysis_mdt/misdetected/{dataset}/cases.csv").set_index("id")
    C = C[C.ref.isin(["L", "R"])]; C = C[C.index.isin(F.index)]
    keys = [n for _, _, n in PAIRS]
    def flags(kind_pref):
        """patient-by-region boolean frames: beyond the band's control 95th percentile (controls: leave-one-out)."""
        res = {}
        for pref in ("s3", "h3"):
            for sd in "LR":
                cols = [f"{pref}_{k}_{sd}" for k in keys]
                fr = pd.DataFrame(False, index=F.index, columns=keys)
                for b, G in F.groupby("band"):
                    ctl = G[G.kind == "control"][cols]
                    for i in G.index:
                        ref = ctl.drop(index=i, errors="ignore")
                        q = ref.quantile(0.95)
                        fr.loc[i] = (G.loc[i, cols].values > q.values) & (G.loc[i, cols].values > 0)
                res[(pref, sd)] = fr
        return res
    Fl = flags(None)
    ctl_ids = F.index[F.kind == "control"]
    def ipsi(pref, i):
        s = C.at[i, "ref"]; return Fl[(pref, s)].loc[i], Fl[(pref, "R" if s == "L" else "L")].loc[i]
    def summarise(ids, label):
        rows = []
        for k in keys:
            iy = np.array([Fl[("s3", C.at[i, "ref"])].at[i, k] for i in ids]); cy = np.array([Fl[("s3", "R" if C.at[i, "ref"] == "L" else "L")].at[i, k] for i in ids])
            ih = np.array([Fl[("h3", C.at[i, "ref"])].at[i, k] for i in ids]); ch = np.array([Fl[("h3", "R" if C.at[i, "ref"] == "L" else "L")].at[i, k] for i in ids])
            b_, c_ = int((iy & ~cy).sum()), int((~iy & cy).sum())
            ctl_rate = float(np.mean([Fl[("s3", sd)].loc[ctl_ids, k].mean() for sd in "LR"])) if len(ctl_ids) else np.nan
            ctl_rate_h = float(np.mean([Fl[("h3", sd)].loc[ctl_ids, k].mean() for sd in "LR"])) if len(ctl_ids) else np.nan
            rows.append(dict(dataset=dataset, stratum=label, n=len(ids), region=pname[k], key=k, lobe=lobe[k],
                             ipsi_hypo=int(iy.sum()), contra_hypo=int(cy.sum()), ipsi_hyper=int(ih.sum()), contra_hyper=int(ch.sum()),
                             ipsi_hypo_pct=round(100 * iy.mean(), 1), contra_hypo_pct=round(100 * cy.mean(), 1),
                             ipsi_hyper_pct=round(100 * ih.mean(), 1), contra_hyper_pct=round(100 * ch.mean(), 1),
                             control_hypo_pct=round(100 * ctl_rate, 1), control_hyper_pct=round(100 * ctl_rate_h, 1),
                             excess_hypo_pct=round(100 * (iy.mean() - cy.mean()), 1),
                             p_mcnemar_hypo=round(binomtest(b_, b_ + c_, 0.5).pvalue, 4) if b_ + c_ else 1.0))
        return rows
    ids_all = list(C.index); rows = summarise(ids_all, "all")
    groups = C.group.astype(str)
    for g in sorted(groups.unique()):
        ids = list(C.index[groups == g])
        if len(ids) >= 5: rows += summarise(ids, g)
    A = pd.DataFrame(rows)
    if dataset == "chalfont":   # where the drawn lesions are (regions covering >= 10 % of a lesion, label side)
        L = pd.read_csv(out / "lesion_reference.csv")
        cnt = pd.Series([r.split("-", 1)[1] for s in L.ref_regions.dropna() for r in s.split(";")]).value_counts()
        A["lesions_in_region"] = A.region.map(cnt).fillna(0).astype(int)   # same short names in both tables
    A.to_csv(out / "region_atlas.csv", index=False)
    a = A[A.stratum == "all"].sort_values("excess_hypo_pct", ascending=False)
    pd.set_option("display.width", 220)
    print(f"=== {dataset}: regions by ipsilateral minus contralateral hypoperfusion beyond the control 95th percentile (n = {len(ids_all)})")
    print(a[["region", "lobe", "ipsi_hypo_pct", "contra_hypo_pct", "excess_hypo_pct", "p_mcnemar_hypo", "ipsi_hyper_pct", "contra_hyper_pct", "control_hypo_pct"]].head(12).to_string(index=False))
    print(a[["region", "ipsi_hypo_pct", "contra_hypo_pct", "excess_hypo_pct"]].tail(5).to_string(index=False))
    return A


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=["inhouse", "chalfont"], required=True); ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--atlas", action="store_true", help="where the asymmetry occurs: per region, hypo/hyper beyond controls ipsi- vs contralateral to the EZ -> region_atlas.csv")
    ap.add_argument("--lesions", action="store_true", help="region-level reference: Chalfont lesion masks (localization, hypo/hyper at the lesion); in-house structure named in the clinical record")
    ap.add_argument("--flow", action="store_true", help="with --regions --dataset chalfont: use the plain Flow map (results_zscore_flow), outputs in perfz/chalfont_flow")
    ap.add_argument("--regions", action="store_true", help="region-level localization: the 37 region pairs against the drawn lesion or the structure named in the record")
    a = ap.parse_args(); out = ROOT / "ez_analysis_mdt/perfz" / a.dataset
    if a.atlas:
        region_atlas(a.dataset, out); sys.exit(0)
    if a.regions:
        region_localization(a.dataset, out, reuse=a.reuse, flow=a.flow); sys.exit(0)
    if a.lesions:
        (lesion_reference if a.dataset == "chalfont" else inhouse_region_reference)(out); sys.exit(0)
    df = pd.read_csv(out / "subjects.csv") if a.reuse and (out / "subjects.csv").exists() else run(a.dataset, out)
    evaluate(df, out, a.dataset)
