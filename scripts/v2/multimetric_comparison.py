#!/usr/bin/env python3
"""Multi-metric comparison of lateralization methods, from a clinician's point of view.

For every method and dataset: how often a call is made (call rate), how often a call is
right (PPV), sensitivity for left and right separately, balanced accuracy counting no-call
as wrong, AUC of the continuous statistic (sign-free, bootstrap CI), positive likelihood
ratio of a call for the predicted side, Cohen's kappa, the control false-positive call rate,
and agreement in the strata that matter clinically (lesional, MRI-negative, temporal,
extratemporal, resection-defined). No single metric is used to rank; the table is printed
with all of them and a short composite summary (rank-sum over PPV, balanced accuracy,
control FP rate and MRI-negative agreement).

Inputs: ez_analysis_mdt/v2/<dataset>/{R_patients,V_patients,summary,R_loo_controls,V_loo_controls}.csv
        results_zscore(/external_chalfont/...)/clinical/cohort_concordance.csv (as-implemented rule)
        optional: as-implemented pseudo-control calls (chalfont: external_chalfont/results_zscore/lateralization/*)
Usage: python scripts/v2/multimetric_comparison.py --dataset inhouse|chalfont
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
import dataset_config  # noqa: E402

rng = np.random.default_rng(1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def auc_sign_free(values, ez):
    """AUC for 'more negative = more left'; values nan-dropped; CI by bootstrap."""
    v = np.asarray(values, float); y = (np.asarray(ez) == "L").astype(int)
    ok = np.isfinite(v); v, y = v[ok], y[ok]
    if y.sum() == 0 or (1 - y).sum() == 0:
        return np.nan, np.nan, np.nan
    def _auc(v, y):
        pos, neg = -v[y == 1], -v[y == 0]       # higher score = more left
        return (np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    a = _auc(v, y); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(v), len(v))
        if y[i].sum() and (1 - y[i]).sum():
            bs.append(_auc(v[i], y[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def kappa(pred, truth):
    cats = ["L", "R"]; n = len(pred)
    po = np.mean(pred == truth)
    pe = sum(np.mean(pred == c) * np.mean(truth == c) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def metrics(df, strata, label, fp_rate=np.nan):
    """df: id, ez (L/R), call (L/R/none), value (continuous, may be nan)."""
    u = df[df.ez.isin(["L", "R"])].copy()
    n = len(u); nL = int((u.ez == "L").sum()); nR = n - nL
    called = u[u.call.isin(["L", "R"])]
    ok_all = (u.call == u.ez)
    sensL = ok_all[u.ez == "L"].mean(); sensR = ok_all[u.ez == "R"].mean()
    ppv = (called.call == called.ez).mean() if len(called) else np.nan
    # positive likelihood ratio of a call for the called side, averaged over sides so that an
    # uninformative always-X rule gives exactly 1.0 despite the 43:50 class imbalance
    tp = ((called.call == called.ez)).sum(); fp = len(called) - tp
    tpL = ((called.call == "L") & (called.ez == "L")).sum(); tpR = ((called.call == "R") & (called.ez == "R")).sum()
    fpL = ((called.call == "L") & (called.ez == "R")).sum(); fpR = ((called.call == "R") & (called.ez == "L")).sum()
    sens_side = np.mean([tpL / nL if nL else 0, tpR / nR if nR else 0])
    fpr_side = np.mean([fpL / nR if nR else 0, fpR / nL if nL else 0])
    lr_pos = (sens_side / fpr_side) if fpr_side > 0 else np.inf
    kap = kappa(called.call.values, called.ez.values) if len(called) > 1 else np.nan
    a, lo, hi = auc_sign_free(u.value, u.ez)
    row = dict(method=label, n=n, nL=nL, nR=nR,
               call_rate=round(len(called) / n, 2), ppv_of_calls=round(ppv, 2) if np.isfinite(ppv) else np.nan,
               _call_rate=len(called) / n, _ppv=ppv if np.isfinite(ppv) else np.nan, _bal=0.5 * (sensL + sensR), _auc=a,
               n_calls=len(called), correct_calls=int(tp),
               sens_left=round(sensL, 2), sens_right=round(sensR, 2),
               balanced_acc=round(0.5 * (sensL + sensR), 3), agree_all=f"{int(ok_all.sum())}/{n}",
               wilson_lo=round(wilson(int(ok_all.sum()), n)[0], 2), wilson_hi=round(wilson(int(ok_all.sum()), n)[1], 2),
               majority=round(max(nL, nR) / n, 2),
               auc=round(a, 2) if np.isfinite(a) else np.nan, auc_lo=round(lo, 2) if np.isfinite(lo) else np.nan, auc_hi=round(hi, 2) if np.isfinite(hi) else np.nan,
               lr_pos=round(lr_pos, 1) if np.isfinite(lr_pos) else np.inf, kappa_calls=round(kap, 2) if np.isfinite(kap) else np.nan,
               control_fp_rate=round(fp_rate, 2) if np.isfinite(fp_rate) else np.nan)
    for sname, mask in strata.items():
        v = u[u.id.isin(mask)]
        if len(v) >= 4:
            o = (v.call == v.ez); L = v.ez == "L"; R = v.ez == "R"
            b = 0.5 * (o[L].mean() + o[R].mean()) if L.any() and R.any() else np.nan
            row[f"{sname}"] = f"{int(o.sum())}/{len(v)} ({b:.2f})" if np.isfinite(b) else f"{int(o.sum())}/{len(v)}"
    return row


def main():
    ap = argparse.ArgumentParser(); dataset_config.add_dataset_args(ap); a = ap.parse_args()
    cfg = dataset_config.configure(a.dataset, perf_variant=getattr(a, "perf_variant", "tc"), band_policy=getattr(a, "band_policy", None))
    gt = cfg.ground_truth(); v2 = BASE / "ez_analysis_mdt/v2" / cfg.name
    # strata membership
    ids = list(gt)
    if cfg.is_inhouse:
        ev = {i: str(gt[i].get("evidence", "")) for i in ids}
        lesional = [i for i in ids if "normal" not in ev[i].lower().split("|")[0]]
        negative = [i for i in ids if i not in lesional]
        temporal = [i for i in ids if "TLE" in str(gt[i].get("thesis_dx", ""))]
        extratemp = [i for i in ids if i not in temporal]
        resected = ["P016", "P017", "P023", "P025", "P026"]
    else:
        sub = pd.read_csv(cfg.base_dir / "external_chalfont/metadata/subjects.csv").set_index("id")
        lesional = [i for i in ids if sub.loc[i, "group"] == "discrete"]; negative = [i for i in ids if sub.loc[i, "group"] == "negative"]
        temporal = [i for i in ids if sub.loc[i, "ez_lobe"] == "temporal"]; extratemp = [i for i in ids if i not in temporal]
        resected = [i for i in ids if sub.loc[i, "reference_tier"] == "resected"]
    strata = {"lesional": lesional, "MRI_negative": negative, "temporal": temporal, "extratemporal": [i for i in extratemp if i], "resection_defined": resected}
    if cfg.is_inhouse:
        strata["invasively_supported"] = strata.pop("resection_defined")   # P016 is stereo-EEG, not resected
    rows = []
    # --- as-implemented voxel-wise rule (clinical tier) -----------------------------------
    cc = pd.read_csv(cfg.output_dir / "clinical" / "cohort_concordance.csv")
    cc["ez"] = cc.patient_id.map(lambda p: gt.get(p, {}).get("ez"))
    cc["call"] = cc.algo_prediction.where(cc.algo_prediction.isin(["L", "R"]), "none")
    cc["value"] = np.nan
    prt = cfg.analysis_dir / "clinical_production_rule_by_tier.csv"
    if prt.exists():   # continuous volume index of the production rule: vol_LI > 0 = more left volume = left call
        t = pd.read_csv(prt); t = t[t.tier == "clinical"].set_index("patient")
        cc["value"] = -cc.patient_id.map(t["vol_LI"])          # negative = left, as for the other statistics
    strong = cc.copy(); strong["call"] = np.where(cc.algo_confidence.str.startswith("Strong"), cc.call, "none")
    strongmod = cc.copy(); strongmod["call"] = np.where(cc.algo_confidence.str.startswith(("Strong", "Moderate")), cc.call, "none")
    fp_asis = fp_sm = fp_strong = np.nan
    pc = cfg.output_dir / "lateralization" / "eval_control_false_positives.csv"   # scripts/chalfont/evaluate_lateralization.py
    if pc.exists():
        d = pd.read_csv(pc).set_index("tier")
        if "clinical" in d.index:
            r = d.loc["clinical"]; fp_asis = float(r["fp_rate_any"]); fp_sm = float(r["fp_rate_strong_moderate"]); fp_strong = float(r["Strong"] / r["n_controls"])
    d0 = cc.rename(columns={"patient_id": "id"})[["id", "ez", "call", "value"]]
    rows.append(metrics(d0, strata, "voxel rule, clinical tier (any call)", fp_asis))
    rows.append(metrics(strongmod.rename(columns={"patient_id": "id"})[["id", "ez", "call", "value"]], strata, "voxel rule, strong+moderate calls only", fp_sm))
    rows.append(metrics(strong.rename(columns={"patient_id": "id"})[["id", "ez", "call", "value"]], strata, "voxel rule, strong calls only", fp_strong))
    # --- enhanced estimators ---------------------------------------------------------
    R = pd.read_csv(v2 / "R_patients.csv"); V = pd.read_csv(v2 / "V_patients.csv"); S = pd.read_csv(v2 / "summary.csv").set_index("statistic")
    lR = pd.read_csv(v2 / "R_loo_controls.csv"); lV = pd.read_csv(v2 / "V_loo_controls.csv")
    for src, loo, stat, label in [(R, lR, "R_temporal", "regional temporal z"), (R, lR, "R_mesial", "regional mesial z"),
                                  (R, lR, "R_all37", "regional all-37 z"), (V, lV, "V_all_t2", "smoothed voxel z-mass (t=2)"),
                                  (R, lR, "Z_all37", "z-first all-37 index"), (R, lR, "Z_temporal", "z-first temporal index"),
                                  (R, lR, "Z_mesial", "z-first mesial index")]:
        if stat not in src.columns:
            continue
        thr = float(np.nanpercentile(np.abs(loo[stat]), 95)); fp = float((np.abs(loo[stat]) >= thr).mean())   # exact, not the rounded summary.csv value
        d = src[["id", "ez", stat]].rename(columns={stat: "value"})
        d_sign = d.copy(); d_sign["call"] = np.where(d.value < 0, "L", np.where(d.value > 0, "R", "none"))   # exact 0 = no call
        d_cal = d.copy(); d_cal["call"] = np.where((np.abs(d.value) >= thr) & (d.value != 0), np.where(d.value < 0, "L", "R"), "none")
        rows.append(metrics(d_sign, strata, f"{label}, sign (always calls)", 1.0))
        rows.append(metrics(d_cal, strata, f"{label}, calibrated call (5% FP)", fp))
    # majority baseline
    base = d0.copy(); base["call"] = "L" if (base.ez == "L").sum() >= (base.ez == "R").sum() else "R"
    base["value"] = 0.0      # a constant call has no continuous statistic: AUC 0.50 (it used to inherit the voxel rule's volume index)
    rows.append(metrics(base, strata, "always majority side", 1.0))
    T = pd.DataFrame(rows)
    for c in ["lesional", "MRI_negative", "temporal", "extratemporal", "resection_defined", "invasively_supported"]:
        if c not in T:
            T[c] = "n<4"
        T[c] = T[c].fillna("n<4")
    # Pareto view (clinician's trade-off): a method is Pareto-optimal if no other method has both a
    # higher call rate and a higher PPV of calls (ties allowed); the composite rank-sum is reported
    # only as a secondary, equal-weight summary over PPV, balanced accuracy, control FP, MRI-negative
    # agreement and AUC.
    cr, pv = T["_call_rate"].values, T["_ppv"].fillna(0).values
    T["pareto_calls_vs_ppv"] = [not any((cr[j] >= cr[i]) and (pv[j] >= pv[i]) and ((cr[j] > cr[i]) or (pv[j] > pv[i])) for j in range(len(T))) for i in range(len(T))]
    def frac(sr): return sr.astype(str).str.extract(r"(\d+)/(\d+)").astype(float).pipe(lambda x: x[0] / x[1])
    comp = pd.DataFrame({"ppv": -T["_ppv"], "bal": -T["_bal"], "fp": T.control_fp_rate,
                         "neg": -frac(T["MRI_negative"]), "auc": -T["_auc"]})
    # mean rank over the criteria available for a method (NaN is not imputed)
    T["composite_rank"] = comp.rank(na_option="keep").mean(axis=1).rank(method="min").astype(int)
    T = T.drop(columns=[c for c in T.columns if c.startswith("_")])
    out = v2 / "multimetric_comparison.csv"; T.to_csv(out, index=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    cols = ["method", "n", "call_rate", "n_calls", "correct_calls", "ppv_of_calls", "sens_left", "sens_right", "balanced_acc", "majority", "auc", "auc_lo", "auc_hi", "lr_pos", "kappa_calls", "control_fp_rate", "lesional", "MRI_negative", "temporal", "extratemporal", "resection_defined", "pareto_calls_vs_ppv", "composite_rank"]
    print(f"\n=== {cfg.name}: multi-metric comparison (n={T.n.iloc[0]}; strata show agree/n (balanced acc)) ===")
    print(T[cols].sort_values(["call_rate", "ppv_of_calls"], ascending=[False, False]).to_string(index=False))
    print(f"\nwritten {out}")


# ---------------------------------------------------------------------------------------------------------
# --cross: the same methods on both cohorts (2026-12-07). Which methods hold on which cohort, and why.
# Inputs: ez_analysis_mdt/misdetected/<dataset>/cases.csv (every method's call per patient, as reported),
# the control AI SD maps, the calibration summaries. Outputs: ez_analysis_mdt/v2/cross_cohort/
#   cohorts.csv  : the properties that differ between the cohorts (size, controls, noise, offset, labels, anatomy)
#   methods.csv  : per method and cohort: right / wrong / no call, balanced accuracy with bootstrap CI, exact
#                  one-sided binomial p against the always-majority baseline, lesional vs MRI-negative agreement,
#                  and the between-cohort difference in balanced accuracy (bootstrap CI) with a classification.
# ---------------------------------------------------------------------------------------------------------
CROSS_METHODS = [   # key in cases.csv, label, class, what the method compares
    ("rule", "#4 voxel cluster rule (pre-specified)", "voxel-wise asymmetry, thresholded clusters", "patient voxel vs mirror, z against controls"),
    ("voxel_mass", "smoothed voxel hypoperfused mass (sign)", "voxel-wise asymmetry, aggregated", "8-mm smoothed voxel z, summed by side"),
    ("perfz", "#3 hypoperfused gray matter (side)", "absolute perfusion vs controls", "CBF against control CBF, no mirror"),
    ("regional_li", "#1 regional LI, Pipeline A (cut fitted in-sample)", "regional asymmetry, within patient", "region vs homologue, no controls"),
    ("regional_z", "regional normative z_LI, temporal (sign)", "regional asymmetry vs controls", "region vs homologue, z against controls"),
    ("regional_z_cal", "regional normative z_LI, calibrated (5 % FP)", "regional asymmetry vs controls, calibrated", "as above, call only beyond the control 95th pct"),
    ("regional_z_flow", "regional normative z_LI on plain Flow (sign)", "regional asymmetry vs controls", "as above, eASL Flow map"),
    ("zfirst", "z-first index AI_z, all 37 pairs (sign)", "regional asymmetry of z vs controls", "each side's z against controls first, then the percentile ratio"),
    ("zfirst_cal", "z-first index, calibrated (5 % FP)", "regional asymmetry of z vs controls, calibrated", "as above, call only beyond the control 95th pct"),
    ("zfirst_flow", "z-first index on plain Flow (sign)", "regional asymmetry of z vs controls", "as above, eASL Flow map"),
    ("sequential_zfirst", "volume call where calibrated, else z-first index", "structural then perfusion", "atrophy first, z-first perfusion otherwise"),
    ("hipp_volume", "hippocampal volume AI, FIRST (sign)", "structural, native T1", "hippocampal volume vs homologue"),
    ("hipp_volume_cal", "hippocampal volume AI, calibrated (5 % FP)", "structural, native T1, calibrated", "as above, beyond the control 95th pct"),
    ("sequential", "volume call where calibrated, else Flow regional z", "structural then perfusion", "atrophy first, perfusion otherwise"),
    ("thesis", "thesis rule: more temporal regions at |AI| >= 10 %", "uncalibrated regional threshold", "fixed 10 % cut, no controls"),
    ("thesis_roi", "thesis ROI reading (presumed EZ known)", "expert reading, unblinded", "reader with the clinical hypothesis"),
    ("thesis_visual", "thesis visual reading (presumed EZ known)", "expert reading, unblinded", "reader with the clinical hypothesis"),
]
COHORT_LABEL = {"inhouse": "In-house (HCP-ASL, n = 13)", "chalfont": "Chalfont (GE eASL, n = 93)"}


def _bal(df, key):
    """Balanced accuracy with no call counted as not right (mean of the left and right sensitivities)."""
    s = [((df.ref == side) & (df[key] == side)).sum() / max(1, (df.ref == side).sum()) for side in "LR"]
    return float(np.mean(s))


def _boot_bal(df, key, n=4000):
    """Bootstrap of the balanced accuracy, resampling patients within each reference side."""
    L, R = df[df.ref == "L"], df[df.ref == "R"]
    out = np.empty(n)
    for b in range(n):
        out[b] = _bal(pd.concat([L.sample(len(L), replace=True, random_state=rng.integers(1 << 31)),
                                 R.sample(len(R), replace=True, random_state=rng.integers(1 << 31))]), key)
    return out


def _binom_ge(k, n, p):
    from scipy.stats import binom
    return float(binom.sf(k - 1, n, p))


def _gm_sd_ai(cfg_root, bands, parc):
    """Median control SD of AI (percent-AI units) in the 37-pair gray matter, over the bands of a cohort."""
    import nibabel as nib
    labels = [10, 49, 17, 53, 18, 54] + list(range(1001, 1036)) + list(range(2001, 2036))
    gm = np.isin(np.asanyarray(nib.load(str(BASE / parc)).dataobj).astype(np.int32), labels)
    vals = []
    for b in bands:
        sd = np.asanyarray(nib.load(str(BASE / cfg_root / "asymmetry/groups" / b / "sd_asymmetry.nii.gz")).dataobj)
        vals.append(float(np.median(sd[gm & (sd > 0)])))
    return float(np.median(vals)), vals


def cross_cohort():
    out = BASE / "ez_analysis_mdt/v2/cross_cohort"; out.mkdir(parents=True, exist_ok=True)
    C = {d: pd.read_csv(BASE / f"ez_analysis_mdt/misdetected/{d}/cases.csv") for d in ("inhouse", "chalfont")}
    C = {d: c[c.ref.isin(["L", "R"])].reset_index(drop=True) for d, c in C.items()}
    # ---- cohort properties ---------------------------------------------------------------------------
    sd_in, sd_in_b = _gm_sd_ai("results_zscore", ["FM_20_39", "FM_40_59", "FM_60_79"], "results_zscore/groups/FM_40_59/consensus_parcellation.nii.gz")
    sd_ch, _ = _gm_sd_ai("external_chalfont/results_zscore", ["CH_ALL"], "external_chalfont/atlas/consensus_parcellation_sym.nii.gz")
    cal = json.load(open(BASE / "external_chalfont/results_zscore/calibration/calibration_summary.json"))
    coh = []
    for d, c in C.items():
        nL, nR = int((c.ref == "L").sum()), int((c.ref == "R").sum()); maj = max(nL, nR)
        k95 = next(k for k in range(len(c) + 1) if _binom_ge(k, len(c), maj / len(c)) < 0.05)
        off = c.global_offset_z.abs()
        coh.append({"cohort": d, "n_unilateral": len(c), "left": nL, "right": nR, "majority_baseline": f"{maj}/{len(c)} ({maj / len(c):.2f})",
                    "right_needed_p05": f"{k95}/{len(c)} ({k95 / len(c):.2f})",
                    "half_width_95ci_at_0p6": round(1.96 * np.sqrt(0.6 * 0.4 / len(c)), 3),
                    "controls": "180 HCP (60 per band), other site" if d == "inhouse" else "66 same-scanner (Chalfont)",
                    "control_sd_ai_gm_median_pct": round(sd_in if d == "inhouse" else sd_ch, 1),
                    "control_sd_ai_by_band": "; ".join(f"{v:.1f}" for v in sd_in_b) if d == "inhouse" else f"{sd_ch:.1f}",
                    "gm_pct_abs_zai_ge_1p96_patients": 12.6 if d == "inhouse" else round(cal["patient_mean_pct"], 1),
                    "gm_pct_abs_zai_ge_1p96_loo_controls": 6.9 if d == "inhouse" else round(cal["control_loo_mean_pct"], 1),
                    "global_offset_abs_median_sd": round(float(off.median()), 2), "global_offset_abs_iqr": f"{off.quantile(.25):.2f}-{off.quantile(.75):.2f}",
                    "reference_tiers": "; ".join(f"{k} {v}" for k, v in c.tier.value_counts().items()),
                    "groups": "; ".join(f"{k} {v}" for k, v in c.group.value_counts().items()),
                    "native_structural": "no (MNI-normalized only)" if d == "inhouse" else "yes (staged native T1, FSL FIRST)"})
    pd.DataFrame(coh).to_csv(out / "cohorts.csv", index=False)
    # ---- methods ---------------------------------------------------------------------------------------
    rows = []
    for key, label, cls, what in CROSS_METHODS:
        r = {"method": key, "label": label, "class": cls, "compares": what}
        boots = {}
        for d, c in C.items():
            if key not in c.columns or c[key].isna().all():
                r[f"{d}_status"] = "not evaluable"; continue
            calls = c[key].fillna("-").astype(str)
            right, called = int((calls == c.ref).sum()), int(calls.isin(["L", "R"]).sum())
            maj = max((c.ref == "L").sum(), (c.ref == "R").sum()) / len(c)
            b = _boot_bal(c.assign(**{key: calls}), key); boots[d] = b
            r.update({f"{d}_status": "evaluated", f"{d}_n": len(c), f"{d}_right": right, f"{d}_wrong": called - right, f"{d}_no_call": len(c) - called,
                      f"{d}_ppv": round(right / called, 3) if called else np.nan,
                      f"{d}_bal": round(_bal(c.assign(**{key: calls}), key), 3),
                      f"{d}_bal_lo": round(float(np.percentile(b, 2.5)), 3), f"{d}_bal_hi": round(float(np.percentile(b, 97.5)), 3),
                      f"{d}_p_vs_majority": round(_binom_ge(right, len(c), maj), 4)})
            for g in ("lesional", "HS", "other lesion", "MRI-negative"):
                m = c.group == g
                if m.sum() >= 4:
                    r[f"{d}_{g.replace(' ', '_').replace('-', '_')}"] = f"{int((calls[m] == c.ref[m]).sum())}/{int(m.sum())}"
        if len(boots) == 2:
            diff = boots["chalfont"] - boots["inhouse"]; lo, hi = np.percentile(diff, [2.5, 97.5])
            r.update({"delta_bal_chalfont_minus_inhouse": round(r["chalfont_bal"] - r["inhouse_bal"], 3), "delta_lo": round(float(lo), 3), "delta_hi": round(float(hi), 3)})
            r["cohort_difference"] = ("better on Chalfont" if lo > 0 else "better in-house" if hi < 0 else "no detectable difference")
        else:
            r["cohort_difference"] = "Chalfont only" if r.get("chalfont_status") == "evaluated" else "in-house only"
        beats = [d for d in C if r.get(f"{d}_status") == "evaluated" and r[f"{d}_p_vs_majority"] < 0.05]
        r["beats_majority_baseline_in"] = ", ".join(beats) or "neither"
        rows.append(r)
    M = pd.DataFrame(rows); M.to_csv(out / "methods.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(coh).T.to_string(header=False))
    cols = ["method", "inhouse_right", "inhouse_no_call", "inhouse_bal", "inhouse_bal_lo", "inhouse_bal_hi", "inhouse_p_vs_majority",
            "chalfont_right", "chalfont_no_call", "chalfont_bal", "chalfont_bal_lo", "chalfont_bal_hi", "chalfont_p_vs_majority",
            "delta_bal_chalfont_minus_inhouse", "delta_lo", "delta_hi", "cohort_difference", "beats_majority_baseline_in"]
    print(M[[c for c in cols if c in M]].to_string(index=False))
    print(f"\nwritten {out}/cohorts.csv, methods.csv")
    return M


if __name__ == "__main__":
    if "--cross" in sys.argv:
        cross_cohort()
    else:
        main()
