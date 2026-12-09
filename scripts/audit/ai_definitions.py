#!/usr/bin/env python3
"""Does the form of the asymmetry index matter?  (audit 2026-11-04)

The pipeline uses AI = 200 (L - R)/(L + R) = 100 (L - R)/mean(L, R): the left-right difference as a percent
of the pair mean.  The constant is cosmetic: z = (AI - mu)/sigma is invariant to any constant factor, so
AI/200 = LI in [-1, 1] gives the identical z map, cluster set and rule output (checked numerically below).
What CAN change the result is the functional form, the normalisation and the scale.  Six definitions are
scored identically on both cohorts, at two scales, against the same-dataset controls with leave-one-out
(LOO) calibration, exactly like scripts/v2/analyze_v2.py:

  ratio      (L - R)/(L + R)                      current (x200 = AI)
  logratio   ln(L / R)                            symmetric in the log domain; ~2 x ratio for small asymmetry
  diff       L - R                                ml/100 g/min; scale depends on global CBF
  diff_gm    (L - R)/GM mean of the subject       global-offset-free difference
  zdiff_raw  z_L - z_R, z per side vs controls    analysis 3 (perfusion z) turned into an asymmetry
  zdiff_gm   same on CBF/GM-mean                  analysis 3 without the global offset
  zratio_raw (z_L - z_R)/(z_L + z_R)              z first, then the AI of the z maps (deck slide 6 proposal,
                                                  2026-12-09); unbounded and its sign flips where z_L + z_R < 0
  zratio_gm  same on CBF/GM-mean
  zabs_raw   (z_L - z_R)/(|z_L| + |z_R|)          sign-safe repair of zratio, bounded [-1, 1]
  zabs_gm    same on CBF/GM-mean
  zphi_raw   (P_L - P_R)/(P_L + P_R), P = Phi(z)   fixed ratio: z turned into its control percentile (0..1), so the
  zphi_gm    same on CBF/GM-mean                  denominator is always positive and the sign is that of z_L - z_R

Voxel statistics: hypoperfused z-mass LI at second-level |z| >= T for T in TS (1.5, 2, 2.5; t2 is the original), and the
signed mean of the second-level z over the left half of the scope ("mean").  --flow scores the external cohort's plain
Flow map (v2_features/chalfont_flow).  After scoring, select_split() estimates how much of the best variant's accuracy is
selection: the best variant is chosen on a random half of the unilateral patients (stratified by side) and scored on the
other half, 500 times -> selection.csv.

Scales: regional (ROI means, v2_features/<dataset>/<ID>_roi.json; temporal set of 10 pairs, mesial 2, all 37)
and voxel-wise (8-mm smoothed CBF on the mirror-symmetric 2.4-mm grid, v2_features/<dataset>/<ID>.npz;
hypoperfused z-mass LI at |z| >= 2 in the temporal and the 37-ROI scope).  For every statistic: sign agreement
with the reference side (negative = left lower = predict L), balanced accuracy, calibrated call at the LOO-control
95th percentile with its control false-positive rate, detection AUC (|stat| patients vs LOO controls) and the best
balanced operating point max_t min(sensitivity, specificity).

Output: ez_analysis_mdt/audit/ai_definitions/{summary.csv, per_subject_<dataset>.csv, identity_check.json}
Usage: python scripts/audit/ai_definitions.py [--dataset chalfont|inhouse|both]

--cascade (index_cascade()): the three best-ranked of the 15 regional indices of src/calculator.py (in-house ranking) carried, beside LI,
through every later stage on both cohorts -> index_cascade.csv, index_cascade_per_subject.csv (needs prep_subject_features.py --roi-sd).
--age (age_reference()): external cohort, the pooled control reference (as run) against 20-year age bands (the in-house design) and an
age-adjusted reference -> age_reference.csv, age_reference_per_subject.csv, age_reference_diagnostics.csv.
"""
import argparse, glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE / "scripts" / "v2"))
import dataset_config  # noqa: E402
import analyze_v2 as A  # noqa: E402

OUT = BASE / "ez_analysis_mdt" / "audit" / "ai_definitions"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)
Z_FIRST = ["zdiff_raw", "zdiff_gm", "zratio_raw", "zratio_gm", "zabs_raw", "zabs_gm", "zphi_raw", "zphi_gm"]
TS = (1.5, 2.0, 2.5)
REG_DEFS = ["ratio", "logratio", "diff", "diff_gm"] + Z_FIRST
VOX_DEFS = ["ratio", "logratio", "diff", "diff_gm"] + Z_FIRST


def z_asym(kind, zL, zR):
    """Left-right asymmetry of two perfusion z values (arrays or Series): difference, literal ratio, sign-safe ratio."""
    if kind.startswith("zdiff"):
        return zL - zR
    if kind.startswith("zpdiff") or kind.startswith("zplr"):     # index cascade: other index shapes on the control percentiles
        from scipy.stats import norm
        pL, pR = norm.cdf(zL), norm.cdf(zR)
        out = (pL - pR) if kind.startswith("zpdiff") else (pL / np.maximum(pR, 1e-12) - 1.0)
        return pd.Series(out, index=zL.index) if isinstance(zL, pd.Series) else out
    if kind.startswith("zphi"):
        from scipy.stats import norm
        pL, pR = norm.cdf(zL), norm.cdf(zR)
        out = (pL - pR) / (pL + pR)
        return pd.Series(out, index=zL.index) if isinstance(zL, pd.Series) else out
    den = (zL + zR) if kind.startswith("zratio") else (abs(zL) + abs(zR))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (zL - zR) / den
    return out.where(np.isfinite(out)) if isinstance(out, pd.Series) else np.where(np.isfinite(out), out, np.nan)
T = 2.0


# ----------------------------------------------------------------------------- scoring helpers
def auc_ci(pos, neg, n=1000):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, np.nan, np.nan
    def _a(p, q): return float(np.mean(p[:, None] > q[None, :]) + 0.5 * np.mean(p[:, None] == q[None, :]))
    a = _a(pos, neg)
    bs = [_a(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]) for _ in range(n)]
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def best_point(s_pat, ez, s_ctl):
    s_pat = np.asarray(s_pat, float); s_ctl = np.asarray(s_ctl, float); ez = np.asarray(ez)
    ok = np.isfinite(s_pat); s_pat, ez = s_pat[ok], ez[ok]; s_ctl = s_ctl[np.isfinite(s_ctl)]
    correct = np.where(s_pat < 0, "L", "R") == ez
    best = (-1.0, np.nan, np.nan, np.nan)
    for t in np.unique(np.concatenate([np.abs(s_pat), np.abs(s_ctl), [0.0]])):
        sens = float(np.mean((np.abs(s_pat) >= t) & correct)); spec = float(np.mean(np.abs(s_ctl) < t))
        if min(sens, spec) > best[0]:
            best = (min(sens, spec), t, sens, spec)
    return best


def score(name, dataset, scale, pat, ctl, gt):
    """pat: DataFrame id, value; ctl: DataFrame id, value (LOO controls)."""
    gtm = {p: gt.get(p, {}).get("ez") for p in pat.id}
    u = pat[[gtm[p] in ("L", "R") for p in pat.id]].copy(); u["ez"] = [gtm[p] for p in u.id]
    u = u[np.isfinite(u.value)]
    nL, nR = int((u.ez == "L").sum()), int((u.ez == "R").sum())
    pred = np.where(u.value < 0, "L", "R"); agree = pred == u.ez.values
    sensL = agree[u.ez.values == "L"].mean() if nL else np.nan; sensR = agree[u.ez.values == "R"].mean() if nR else np.nan
    thr = float(np.nanpercentile(np.abs(ctl.value), 95))
    called = np.abs(u.value.values) >= thr
    fp = float(np.mean(np.abs(ctl.value.values) >= thr))
    auc, lo, hi = auc_ci(np.abs(u.value.values), np.abs(ctl.value.values))
    bp = best_point(u.value.values, u.ez.values, ctl.value.values)
    lo_w, hi_w = A.wilson(int(agree.sum()), len(u))
    return dict(dataset=dataset, scale=scale, definition=name, n=len(u), nL=nL, nR=nR,
                sign_agree=int(agree.sum()), sign_acc=round(float(agree.mean()), 3),
                balanced=round(float(0.5 * (sensL + sensR)), 3), wilson=f"{lo_w:.2f}-{hi_w:.2f}",
                thr=round(thr, 4), n_called=int(called.sum()), called_correct=int((called & agree).sum()),
                control_fp=round(fp, 3), det_auc=round(auc, 3), det_auc_ci=f"{lo:.2f}-{hi:.2f}",
                best_min_sens_spec=round(bp[0], 3), best_t=round(float(bp[1]), 4) if np.isfinite(bp[1]) else np.nan,
                ctrl_sd_raw=round(float(np.nanstd(ctl.value.values)), 4))


# ----------------------------------------------------------------------------- regional
def pair_values(roi, kind):
    g = roi["gm_mean"]; out = {}
    for l, r, n in A.PAIRS:
        a, b = roi[str(l)]["mean"], roi[str(r)]["mean"]
        if not (a and b and a > 0 and b > 0 and g):
            out[n] = np.nan; continue
        if kind == "ratio": out[n] = (a - b) / (a + b)
        elif kind == "ratio200": out[n] = 200 * (a - b) / (a + b)
        elif kind == "logratio": out[n] = float(np.log(a / b))
        elif kind == "diff": out[n] = a - b
        elif kind == "diff_gm": out[n] = (a - b) / g
        elif kind == "lr": out[n] = a / b - 1.0                      # calculator.ratio = L/R, shifted so that 0 = symmetric
        elif kind in ("glass", "cvr"):                               # need the within-region voxel SD (prep_subject_features.py --roi-sd)
            sa, sb = roi[str(l)].get("sd"), roi[str(r)].get("sd")
            if not (sa and sb): out[n] = np.nan
            elif kind == "glass": out[n] = (a - b) / sb              # calculator.glass_delta_asymmetry: right side = reference SD
            else: out[n] = (sa / a) / (sb / b) - 1.0                 # calculator.cv_ratio = CV_L / CV_R, shifted
        elif kind == "L_raw": out[n] = a
        elif kind == "R_raw": out[n] = b
        elif kind == "L_gm": out[n] = a / g
        elif kind == "R_gm": out[n] = b / g
    return out


PAIR_KINDS = ("ratio", "ratio200", "logratio", "diff", "diff_gm", "lr", "glass", "cvr")


def regional(cfg, feat, gt, patients, pband, bands, ctrl_ids, rows, per_subject, identity, kinds=None, loo_ids=None):
    loo_ids = loo_ids or ctrl_ids      # controls scored as pseudo-patients per band (age bands: each control once, in its own band)
    sets = {"temporal": A.TEMPORAL, "mesial": A.MESIAL, "all37": [n for _, _, n in A.PAIRS]}
    roi = {s: A.load_roi(feat, s) for b in bands for s in ctrl_ids[b]}
    roi.update({p: A.load_roi(feat, p) for p in patients})
    frames = {}
    for kind in ["ratio", "ratio200", "logratio", "diff", "diff_gm", "L_raw", "R_raw", "L_gm", "R_gm"]:
        frames[kind] = {b: pd.DataFrame([pair_values(roi[c], kind) for c in ctrl_ids[b]], index=ctrl_ids[b]) for b in bands}

    def first_level(kind, sid, b, loo):
        """asymmetry value vector (one per pair) for subject sid; controls LOO where a z is involved."""
        if kind in PAIR_KINDS:
            return pd.Series(pair_values(roi[sid], kind))
        if kind == "zli":                    # calculator.zscore_asymmetry_vector: LI standardized within the subject across the pairs
            v = pd.Series(pair_values(roi[sid], "ratio")); return (v - v.mean()) / v.std(ddof=1)
        side = "gm" if kind.endswith("_gm") else "raw"
        L = pd.Series(pair_values(roi[sid], f"L_{side}")); R = pd.Series(pair_values(roi[sid], f"R_{side}"))
        zL = A.zscore_frame(frames[f"L_{side}"][b], L, loo_index=loo); zR = A.zscore_frame(frames[f"R_{side}"][b], R, loo_index=loo)
        return z_asym(kind, zL, zR)

    for kind in (kinds or REG_DEFS + ["ratio200"]):
        ctl_first = {b: pd.DataFrame([first_level(kind, c, b, c) for c in ctrl_ids[b]], index=ctrl_ids[b]) for b in bands}
        stat_c, stat_p = {k: [] for k in sets}, {k: [] for k in sets}
        zc_store = {}
        for b in bands:
            for c in loo_ids[b]:
                z = A.zscore_frame(ctl_first[b], ctl_first[b].loc[c], loo_index=c); zc_store[c] = z
                for k, s in sets.items():
                    stat_c[k].append((c, float(np.nanmean([z[n] for n in s]))))
        for p in patients:
            b = pband[p]; z = A.zscore_frame(ctl_first[b], first_level(kind, p, b, None)); zc_store[p] = z
            for k, s in sets.items():
                stat_p[k].append((p, float(np.nanmean([z[n] for n in s]))))
        if kind == "ratio200":
            identity["regional_max_abs_dz_ratio_vs_ratio200"] = float(max(
                np.nanmax(np.abs(zc_store[s].values - identity["_reg_ratio_z"][s].values)) for s in zc_store))
            continue
        if kind == "ratio":
            identity["_reg_ratio_z"] = dict(zc_store)
        for k in sets:
            pat = pd.DataFrame(stat_p[k], columns=["id", "value"]); ctl = pd.DataFrame(stat_c[k], columns=["id", "value"])
            rows.append(score(f"{kind}", cfg.name, f"regional_{k}", pat, ctl, gt))
            for _, r in pat.iterrows(): per_subject.append(dict(dataset=cfg.name, id=r.id, role="patient", scale=f"regional_{k}", definition=kind, value=r.value))
            for _, r in ctl.iterrows(): per_subject.append(dict(dataset=cfg.name, id=r.id, role="loo_control", scale=f"regional_{k}", definition=kind, value=r.value))


# ----------------------------------------------------------------------------- voxel-wise (8-mm smoothed grid)
class Acc:
    def __init__(self, shape):
        self.S = np.zeros(shape); self.SS = np.zeros(shape); self.C = np.zeros(shape, np.int32)
    def add(self, x, v): self.S[v] += x[v]; self.SS[v] += x[v] ** 2; self.C[v] += 1
    def z(self, x, v, loo=False, floor=0.0):
        S, SS, C = self.S.copy(), self.SS.copy(), self.C.copy()
        if loo: S[v] -= x[v]; SS[v] -= x[v] ** 2; C[v] -= 1
        ok = C >= 10; m = np.where(ok, S / np.maximum(C, 1), 0); var = np.where(ok, SS / np.maximum(C, 1) - m ** 2, 0)
        var = var * C / np.maximum(C - 1, 1); sd = np.sqrt(np.maximum(var, 0)); sd = np.maximum(sd, np.flip(sd, 0)); sd = np.maximum(sd, floor)
        z = np.zeros_like(x); good = ok & v & (sd > 1e-9); z[good] = (x[good] - m[good]) / sd[good]
        return np.clip(z, -20, 20), good


def voxel(cfg, feat, gt, patients, pband, bands, ctrl_ids, rows, per_subject, identity, kinds=None, loo_ids=None):
    loo_ids = loo_ids or ctrl_ids
    maps, parcs = {}, {}
    for b in bands:
        for c in ctrl_ids[b]:
            z = np.load(feat / f"{c}.npz"); maps[c] = z["perf"].astype(np.float32); parcs[c] = z["parc"]
    for p in patients:
        z = np.load(feat / f"{p}.npz"); maps[p] = z["perf"].astype(np.float32)
    gm = {s: A.load_roi(feat, s)["gm_mean"] for s in maps}
    shape = next(iter(maps.values())).shape
    nx0 = shape[0]; left = np.zeros(shape, bool); left[nx0 // 2 + 1:] = True; right = np.zeros(shape, bool); right[: nx0 // 2] = True
    scope, tscope = {}, {}
    for b in bands:
        votes = np.zeros(shape, np.int32); votes_t = np.zeros(shape, np.int32)
        for c in ctrl_ids[b]:
            votes += np.isin(parcs[c], A.SCOPE_LABELS); votes_t += np.isin(parcs[c], A.TEMPORAL_CTX_LABELS + [17, 53, 18, 54])
        n = len(ctrl_ids[b]); s = votes > n / 2; s &= np.flip(s, 0); t = votes_t > n / 2; t &= np.flip(t, 0)
        scope[b], tscope[b] = s, t
    valid = {s: (maps[s] > 0) & (np.flip(maps[s], 0) > 0) for s in maps}

    # first-level per-voxel perfusion z (analysis 3) for the zdiff definitions
    perf_acc = {b: Acc(shape) for b in bands}; perfgm_acc = {b: Acc(shape) for b in bands}
    for b in bands:
        for c in ctrl_ids[b]:
            v = maps[c] > 0; perf_acc[b].add(maps[c].astype(np.float64), v); perfgm_acc[b].add(maps[c].astype(np.float64) / gm[c], v)

    def asym(kind, s, b, loo):
        L = maps[s].astype(np.float64); R = np.flip(L, 0); v = valid[s]; out = np.zeros(shape)
        if kind in ("ratio", "ratio200"):
            f = 200.0 if kind == "ratio200" else 1.0; out[v] = f * (L[v] - R[v]) / (L[v] + R[v])
        elif kind == "logratio": out[v] = np.log(L[v] / R[v])
        elif kind == "lr": out[v] = L[v] / R[v] - 1.0
        elif kind == "diff": out[v] = L[v] - R[v]
        elif kind == "diff_gm": out[v] = (L[v] - R[v]) / gm[s]
        elif kind in Z_FIRST:
            raw = not kind.endswith("_gm")
            acc = perf_acc[b] if raw else perfgm_acc[b]
            x = L if raw else L / gm[s]
            zp, g = acc.z(x, L > 0, loo=loo); zp[~g] = 0.0
            d = z_asym(kind, zp, np.flip(zp, 0)); vv = v & g & np.flip(g, 0) & np.isfinite(d); out[vv] = d[vv]; return out, vv
        return out, v

    def stat_of(z, good, b):
        row = {}
        for nm, sc in (("temporal", tscope[b]), ("all", scope[b])):
            m = good & sc
            for t_ in TS:
                hl = float(np.abs(z[m & left & (z <= -t_)]).sum()); hr = float(np.abs(z[m & right & (z <= -t_)]).sum())
                row[f"{nm}_t{t_:g}"] = (hr - hl) / (hl + hr) if (hl + hr) > 0 else 0.0
            row[f"{nm}_mean"] = float(np.mean(z[m & left])) if (m & left).any() else 0.0   # antisymmetric map: left half
        return row

    for kind in (kinds or VOX_DEFS + ["ratio200"]):
        acc = {b: Acc(shape) for b in bands}
        amaps = {}
        for b in bands:
            for c in ctrl_ids[b]:
                a, v = asym(kind, c, b, loo=True); amaps[(b, c)] = (a, v); acc[b].add(a, v)
        keys = [f"{nm}_{s}" for nm in ("temporal", "all") for s in [f"t{t_:g}" for t_ in TS] + ["mean"]]
        stat_c, stat_p = {k: [] for k in keys}, {k: [] for k in keys}
        zstore = {}
        for b in bands:
            for c in loo_ids[b]:
                a, v = amaps[(b, c)]; z, g = acc[b].z(a, v, loo=True); zstore[c] = z
                for k, val in stat_of(z, g, b).items(): stat_c[k].append((c, val))
        for p in patients:
            b = pband[p]; a, v = asym(kind, p, b, loo=False); z, g = acc[b].z(a, v); zstore[p] = z
            for k, val in stat_of(z, g, b).items(): stat_p[k].append((p, val))
        if kind == "ratio200":
            identity["voxel_max_abs_dz_ratio_vs_ratio200"] = float(max(np.max(np.abs(zstore[s] - identity["_vox_ratio_z"][s])) for s in zstore))
            continue
        if kind == "ratio":
            identity["_vox_ratio_z"] = zstore
        for k in keys:
            pat = pd.DataFrame(stat_p[k], columns=["id", "value"]); ctl = pd.DataFrame(stat_c[k], columns=["id", "value"])
            rows.append(score(kind, cfg.name, f"voxel8mm_{k}", pat, ctl, gt))
            sc = f"voxel8mm_{k.split('_')[0]}" if k.endswith(f"_t{T:g}") else f"voxel8mm_{k}"   # t2 keeps its old name
            for _, r in pat.iterrows(): per_subject.append(dict(dataset=cfg.name, id=r.id, role="patient", scale=sc, definition=kind, value=r.value))
            for _, r in ctl.iterrows(): per_subject.append(dict(dataset=cfg.name, id=r.id, role="loo_control", scale=sc, definition=kind, value=r.value))


# ----------------------------------------------------------------------------- age reference (2026-12-09)
# Question (user goal): in-house, every patient is compared with the 60 controls of its own 20-year age band; the external
# cohort is compared with all 66 controls pooled (the pre-specified reference, band_policy 'all').  Does the in-house design,
# applied to the external cohort, change anything?  Three references, same statistics, same calls:
#   pooled  = all controls (as run)
#   bands   = the control band of the subject's age, exactly as dataset_config assigns it with band_policy 'specific'
#             (bands with >= 10 controls; unknown age or an age outside them falls back to the pooled band); every control
#             is scored once as a pseudo-patient, in its own band, with itself left out
#   age_adj = all controls with a known age, the control mean modelled as a straight line in age (per region and side for the
#             z-first index, per pair for LI) and the SD taken from the residuals: age is removed without dividing the sample
AGE_KINDS = ["ratio", "zphi_raw"]


def _age_resid_z(frame, ages, x, age_x, loo=None):
    """z of x against the controls' age-regression line (residual SD, n - 2); plain z when the subject's age is unknown."""
    c = frame.drop(index=loo) if loo is not None else frame
    if not np.isfinite(age_x):
        return (x - c.mean()) / c.std(ddof=1)
    a = ages.reindex(c.index).values.astype(float); out = {}
    for col in c.columns:
        y = c[col].values.astype(float); m = np.isfinite(y) & np.isfinite(a)
        if m.sum() < 10:
            out[col] = np.nan; continue
        b1, b0 = np.polyfit(a[m], y[m], 1); r = y[m] - (b0 + b1 * a[m]); sd = float(np.sqrt((r ** 2).sum() / (m.sum() - 2)))
        out[col] = (x[col] - (b0 + b1 * age_x)) / sd if sd > 0 else np.nan
    return pd.Series(out)


def _age_adjusted_regional(feat, gt, patients, ctrl, ages, name):
    """LI-first and z-first regional statistics against the age-regression reference.  Returns score rows and per-subject values."""
    sets = {"temporal": A.TEMPORAL, "mesial": A.MESIAL, "all37": [n for _, _, n in A.PAIRS]}
    roi = {s: A.load_roi(feat, s) for s in list(ctrl) + list(patients)}
    fr = {k: pd.DataFrame([pair_values(roi[c], k) for c in ctrl], index=ctrl) for k in ("ratio", "L_raw", "R_raw")}
    age = lambda s: float(ages.get(s, np.nan))
    def aiz(s, loo, adj=True):
        a_ = age(s) if adj else np.nan
        zL = _age_resid_z(fr["L_raw"], ages, pd.Series(pair_values(roi[s], "L_raw")), a_, loo)
        zR = _age_resid_z(fr["R_raw"], ages, pd.Series(pair_values(roi[s], "R_raw")), a_, loo)
        return z_asym("zphi_raw", zL, zR)
    ctl_aiz = pd.DataFrame([aiz(c, c) for c in ctrl], index=ctrl)
    # a subject without a recorded age keeps the pooled statistic end to end (both levels), never a mixture of the two references
    ctl_aiz_pool = pd.DataFrame([aiz(c, c, adj=False) for c in ctrl], index=ctrl)
    z = {"ratio": {}, "zphi_raw": {}}
    for c in ctrl:
        z["ratio"][c] = _age_resid_z(fr["ratio"], ages, fr["ratio"].loc[c], age(c), c)
        z["zphi_raw"][c] = A.zscore_frame(ctl_aiz, ctl_aiz.loc[c], loo_index=c) if np.isfinite(age(c)) else A.zscore_frame(ctl_aiz_pool, ctl_aiz_pool.loc[c], loo_index=c)
    for p in patients:
        z["ratio"][p] = _age_resid_z(fr["ratio"], ages, pd.Series(pair_values(roi[p], "ratio")), age(p))
        z["zphi_raw"][p] = A.zscore_frame(ctl_aiz, aiz(p, None)) if np.isfinite(age(p)) else A.zscore_frame(ctl_aiz_pool, aiz(p, None, adj=False))
    rows, per = [], []
    for kind in AGE_KINDS:
        for k, s in sets.items():
            val = lambda i: float(np.nanmean([z[kind][i][n] for n in s]))
            pat = pd.DataFrame([(p, val(p)) for p in patients], columns=["id", "value"]); ctl = pd.DataFrame([(c, val(c)) for c in ctrl], columns=["id", "value"])
            rows.append(score(kind, name, f"regional_{k}", pat, ctl, gt))
            per += [dict(dataset=name, id=r.id, role="patient", scale=f"regional_{k}", definition=kind, value=r.value) for _, r in pat.iterrows()]
            per += [dict(dataset=name, id=r.id, role="loo_control", scale=f"regional_{k}", definition=kind, value=r.value) for _, r in ctl.iterrows()]
    return rows, per


def age_reference_rule(tier="clinical"):
    """Primary cluster rule (06_, clinical tier) of the pooled run against the age-band run: agreement, control call rate, direction classes."""
    rows, ok = [], {}
    for ref, pol in (("pooled", "all"), ("bands", "specific")):
        d = dataset_config.configure("chalfont", perf_variant="tc", band_policy=pol).analysis_dir
        if not (d / "eval_production_rule_per_patient.csv").exists():
            return None
        E = pd.read_csv(d / "eval_production_rule_per_patient.csv"); E = E[(E.tier == tier) & E.truth.isin(["L", "R"])].set_index("id")
        F = pd.read_csv(d / "eval_control_false_positives.csv").set_index("tier").loc[tier]
        D = pd.read_csv(d / "eval_direction_profile.csv"); D = D[D.truth.isin(["L", "R"])]
        c = E.correct.astype(bool); ok[ref] = c; ez = E.truth.values
        row = dict(dataset="chalfont", reference=ref, scale=f"voxel_rule_{tier}", definition="primary rule (06_)", n=len(E), sign_agree=int(c.sum()),
                   balanced=round(float(0.5 * (c[ez == "L"].mean() + c[ez == "R"].mean())), 3),
                   n_controls=int(F.n_controls), controls_strong_moderate=int(F.strong_or_moderate), control_fp=round(float(F.fp_rate_strong_moderate), 3),
                   hyper_dominant=int((D.phenotype == "hyper").sum()), hypo_dominant=int((D.phenotype == "hypo").sum()), mixed=int((D.phenotype == "mixed").sum()),
                   calls_changed=0)
        for s_ in ("Strong", "Moderate", "Weak", "Bilateral"):
            m = (E.strength == s_).values; row[f"{s_.lower()}_correct"] = int(c[m].sum()); row[f"{s_.lower()}_n"] = int(m.sum())
        if ref != "pooled":
            j = c.index.intersection(ok["pooled"].index); g_, l_, p_ = _mcnemar(c[j], ok["pooled"][j]); row.update(gained_vs_pooled=g_, lost_vs_pooled=l_, p_vs_pooled=p_)
            E0 = pd.read_csv(dataset_config.configure("chalfont", perf_variant="tc", band_policy="all").analysis_dir / "eval_production_rule_per_patient.csv")
            E0 = E0[E0.tier == tier].set_index("id"); row["calls_changed"] = int((E.pred.reindex(j) != E0.pred.reindex(j)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def age_reference():
    """External cohort: pooled reference (as run) against 20-year age bands (as in-house) and an age-adjusted reference."""
    from scipy.stats import spearmanr, mannwhitneyu
    sub = pd.read_csv(BASE / "external_chalfont/metadata/subjects.csv").set_index("id"); ages = sub.age_at_scan.astype(float)
    rows, per, diag = [], [], []
    for flow in (False, True):
        cfg, feat, gt, patients, pband, bands, ctrl_ids = setup("chalfont", flow); name = "chalfont" + ("_flow" if flow else "")
        cb = dataset_config.configure("chalfont", perf_variant="tc", band_policy="specific")
        bb = [g for g in cb.available_groups() if len(cb.control_ids(g)) >= 10]
        cid = {b: [c for c in cb.control_ids(b) if (feat / f"{c}.npz").exists()] for b in bb}
        loo = {b: [c for c in cb.pseudo_control_ids(b) if c in cid[b]] for b in bb}
        pb = {p: cb.groups_for_patient(p)[0] for p in patients}
        assert sorted(c for b in bb for c in loo[b]) == sorted(ctrl_ids[bands[0]]), "every control is scored once"
        for ref, (bs, cs, ls, pbs) in {"pooled": (bands, ctrl_ids, None, pband), "bands": (bb, cid, loo, pb)}.items():
            r_, p_ = [], []
            regional(cfg, feat, gt, patients, pbs, bs, cs, r_, p_, {}, kinds=AGE_KINDS, loo_ids=ls)
            if not flow:
                voxel(cfg, feat, gt, patients, pbs, bs, cs, r_, p_, {}, kinds=AGE_KINDS, loo_ids=ls)
            for r in r_: r.update(dataset=name, reference=ref)
            for r in p_: r.update(dataset=name, reference=ref, band=(pbs.get(r["id"]) or next((b for b in bs if r["id"] in (ls or cs)[b]), None)))
            rows += r_; per += p_
        ctrl = ctrl_ids[bands[0]]
        r_, p_ = _age_adjusted_regional(feat, gt, patients, ctrl, ages, name)
        for r in r_: r.update(reference="age_adj")
        for r in p_: r.update(reference="age_adj", band=("age known" if np.isfinite(ages.get(r["id"], np.nan)) else "age unknown: pooled"))
        rows += r_; per += p_
        # how much do the quantities depend on age in the controls, and how different are the two groups' ages?
        roi = {c: A.load_roi(feat, c) for c in ctrl}; a = ages.reindex(ctrl); ok = a.notna().values
        uni = [p for p in patients if gt.get(p, {}).get("ez") in ("L", "R")]; pa = ages.reindex(uni)
        def dep(frame):
            rr = [spearmanr(a.values[ok], frame[c].values[ok], nan_policy="omit") for c in frame.columns]
            return int(sum(r.pvalue < 0.05 for r in rr)), frame.shape[1], float(np.median([abs(r.statistic) for r in rr]))
        side = pd.DataFrame([{**{f"{n}_L": v for n, v in pair_values(roi[c], "L_raw").items()}, **{f"{n}_R": v for n, v in pair_values(roi[c], "R_raw").items()}} for c in ctrl], index=ctrl)
        li = pd.DataFrame([pair_values(roi[c], "ratio") for c in ctrl], index=ctrl)
        gm = pd.Series({c: roi[c]["gm_mean"] for c in ctrl}); g = spearmanr(a.values[ok], gm.values[ok])
        b1 = np.polyfit(a.values[ok], gm.values[ok], 1)[0]
        d = dict(dataset=name, n_controls=len(ctrl), controls_age_known=int(ok.sum()), control_age_median=float(a.median()), control_age_min=float(a.min()), control_age_max=float(a.max()),
                 n_patients=len(uni), patients_age_known=int(pa.notna().sum()), patient_age_median=float(pa.median()), patient_age_min=float(pa.min()), patient_age_max=float(pa.max()),
                 age_p_mwu=float(mannwhitneyu(pa.dropna(), a.dropna()).pvalue),
                 gm_cbf_rho_age=float(g.statistic), gm_cbf_p=float(g.pvalue), gm_cbf_slope_pct_per_decade=float(100 * 10 * b1 / gm.mean()))
        for nm, fr_ in (("side_cbf", side), ("li", li)):
            k, n, med = dep(fr_); d.update({f"{nm}_n_p05": k, f"{nm}_n": n, f"{nm}_median_abs_rho": med})
        P0 = pd.DataFrame([r for r in per if r["dataset"] == name and r["reference"] == "pooled" and r["role"] == "loo_control"])
        for sc, df_ in (("regional_all37", "zphi_raw"), ("regional_temporal", "ratio"), ("regional_all37", "ratio")):
            v = P0[(P0.scale == sc) & (P0.definition == df_)].set_index("id").value.reindex(ctrl)
            s_ = spearmanr(a.values[ok], v.values[ok]); s2 = spearmanr(a.values[ok], np.abs(v.values[ok]))
            d[f"{sc}_{df_}_rho_age"] = float(s_.statistic); d[f"{sc}_{df_}_p"] = float(s_.pvalue); d[f"{sc}_{df_}_abs_rho_age"] = float(s2.statistic); d[f"{sc}_{df_}_abs_p"] = float(s2.pvalue)
        # control SD of LI inside a band relative to the pooled SD (smaller than 1 = the band is a tighter reference)
        for b in bb:
            if not cb._is_all_ages(b):
                d[f"li_sd_ratio_{b}"] = float(np.nanmedian(li.loc[cid[b]].std(ddof=1) / li.std(ddof=1))); d[f"n_{b}"] = len(cid[b])
                d[f"patients_{b}"] = int(sum(pb[p] == b for p in uni))
        d["patients_pooled_fallback"] = int(sum(cb._is_all_ages(pb[p]) for p in uni))
        # global offset (gray-matter mean CBF as a z-score against the reference): the input of the direction class and of analysis 3
        gmp = pd.Series({p: A.load_roi(feat, p)["gm_mean"] for p in uni}, dtype=float); gf = gm.to_frame("gm")
        off = {"pooled": (gmp - gm.mean()) / gm.std(ddof=1),
               "bands": pd.Series({p: (gmp[p] - gm[cid[pb[p]]].mean()) / gm[cid[pb[p]]].std(ddof=1) for p in uni}),
               "age_adj": pd.Series({p: _age_resid_z(gf, ages, pd.Series({"gm": gmp[p]}), float(ages.get(p, np.nan)))["gm"] for p in uni})}
        known = pa.notna().values
        for k, o in off.items():
            o = o.reindex(uni); d[f"offset_{k}_median"] = float(o.median()); d[f"offset_{k}_median_abs"] = float(o.abs().median())
            d[f"offset_{k}_n_above_1"] = int((o > 1).sum()); d[f"offset_{k}_n_below_m1"] = int((o < -1).sum())
            d[f"offset_{k}_median_age_known"] = float(o[known].median())
            for r in ({"id": p, "dataset": name, "reference": k, "role": "patient", "scale": "global_offset", "definition": "gm_mean_z", "value": float(o[p]),
                       "band": (bands[0] if k == "pooled" else pb[p] if k == "bands" else ("age known" if np.isfinite(ages.get(p, np.nan)) else "age unknown: pooled"))} for p in uni):
                per.append(r)
        # offset as a percentage of the reference mean (the SD units differ between references)
        b1_, b0_ = np.polyfit(a.values[ok], gm.values[ok], 1)
        ref_mean = {"pooled": pd.Series(gm.mean(), index=uni), "bands": pd.Series({p: gm[cid[pb[p]]].mean() for p in uni}),
                    "age_adj": pd.Series({p: (b0_ + b1_ * ages[p]) if np.isfinite(ages.get(p, np.nan)) else gm.mean() for p in uni})}
        for k, m_ in ref_mean.items():
            d[f"offset_{k}_median_pct"] = float((100 * (gmp - m_) / m_).median())
        # spread of the control statistic by age, calibrated false positives by age group, and the statistic's dependence on the offset
        PB = pd.DataFrame([r for r in per if r["dataset"] == name]); young = [c for c in ctrl if 20 <= a.get(c, np.nan) < 40]; older = [c for c in ctrl if a.get(c, np.nan) >= 40]
        d["n_controls_20_39"], d["n_controls_40plus"] = len(young), len(older)
        goff_c = (gm - gm.mean()) / gm.std(ddof=1)
        for sc, df_, tag in (("regional_all37", "zphi_raw", "zfirst"), ("regional_temporal", "ratio", "li_temporal"), ("regional_all37", "ratio", "li_all37")):
            for ref in ("pooled", "bands", "age_adj"):
                v = PB[(PB.reference == ref) & (PB.role == "loo_control") & (PB.scale == sc) & (PB.definition == df_)].set_index("id").value
                thr_ = float(np.nanpercentile(np.abs(v), 95))
                d[f"{tag}_{ref}_ctrl_sd_20_39"] = float(v.reindex(young).std(ddof=1)); d[f"{tag}_{ref}_ctrl_sd_40plus"] = float(v.reindex(older).std(ddof=1))
                d[f"{tag}_{ref}_fp_20_39"] = int((v.reindex(young).abs() >= thr_).sum()); d[f"{tag}_{ref}_fp_40plus"] = int((v.reindex(older).abs() >= thr_).sum())
                vv = v.reindex(ctrl); m2 = ok & np.isfinite(vv.values); d[f"{tag}_{ref}_abs_rho_age"] = float(spearmanr(a.values[m2], np.abs(vv.values[m2])).statistic)
            vp = PB[(PB.reference == "pooled") & (PB.role == "patient") & (PB.scale == sc) & (PB.definition == df_)].set_index("id").value.reindex(uni)
            vc = PB[(PB.reference == "pooled") & (PB.role == "loo_control") & (PB.scale == sc) & (PB.definition == df_)].set_index("id").value.reindex(ctrl)
            d[f"{tag}_abs_rho_offset_patients"] = float(spearmanr(vp.abs(), off["pooled"].reindex(uni)).statistic)
            d[f"{tag}_abs_rho_offset_controls"] = float(spearmanr(vc.abs(), goff_c.reindex(ctrl)).statistic)
            # how close to zero were the calls that changed side?
            for ref in ("bands", "age_adj"):
                v2 = PB[(PB.reference == ref) & (PB.role == "patient") & (PB.scale == sc) & (PB.definition == df_)].set_index("id").value.reindex(uni)
                ch = np.sign(v2) != np.sign(vp); d[f"{tag}_{ref}_changed_max_abs_pooled"] = float(vp.abs()[ch].max()) if ch.any() else 0.0
                d[f"{tag}_{ref}_to_right"] = int(((np.sign(v2) > 0) & ch).sum()); d[f"{tag}_{ref}_to_left"] = int(((np.sign(v2) < 0) & ch).sum())
        diag.append(d)
    S = pd.DataFrame(rows); P = pd.DataFrame(per)
    # paired comparison with the pooled reference, and the patients whose reference actually changed
    gt = dataset_config.configure("chalfont", perf_variant="tc", band_policy=None).ground_truth()
    def ok_(ds, ref, sc, df_):
        s = P[(P.dataset == ds) & (P.reference == ref) & (P.role == "patient") & (P.scale == sc) & (P.definition == df_)].set_index("id").value
        s = s[[gt.get(i, {}).get("ez") in ("L", "R") for i in s.index]]
        return pd.Series(np.where(s < 0, "L", "R") == np.array([gt[i]["ez"] for i in s.index]), index=s.index), s
    extra = []
    for _, r in S.iterrows():
        sc = "voxel8mm_all" if r.scale == f"voxel8mm_all_t{T:g}" else ("voxel8mm_temporal" if r.scale == f"voxel8mm_temporal_t{T:g}" else r.scale)
        a_, va = ok_(r.dataset, r.reference, sc, r.definition); b_, vb = ok_(r.dataset, "pooled", sc, r.definition)
        j = a_.index.intersection(b_.index); g_, l_, p_ = _mcnemar(a_[j], b_[j])
        e = dict(gained_vs_pooled=g_, lost_vs_pooled=l_, p_vs_pooled=p_, sign_changed=int((np.sign(va[j]) != np.sign(vb[j])).sum()),
                 spearman_with_pooled=round(float(spearmanr(va[j], vb[j]).statistic), 3))
        if r.reference == "bands":
            bnd = P[(P.dataset == r.dataset) & (P.reference == "bands") & (P.role == "patient") & (P.scale == sc) & (P.definition == r.definition)].set_index("id").band.reindex(j)
            for b in sorted(bnd.dropna().unique()):
                m = (bnd == b).values; e[f"n_{b}"] = int(m.sum()); e[f"correct_{b}"] = int(a_[j][m].sum()); e[f"pooled_correct_{b}"] = int(b_[j][m].sum())
        extra.append(e)
    S = pd.concat([S.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    # sequential rule: calibrated hippocampal volume call first (volume_ai_chalfont.py), else the sign of the regional statistic
    V = pd.read_csv(BASE / "ez_analysis_mdt/audit/first_chalfont/volume_ai.csv").set_index("id")
    ctl_all = sorted(P[(P.role == "loo_control") & (P.reference == "pooled")].id.unique())
    th = float(np.nanpercentile(np.abs(V.reindex(ctl_all).hipp_ai), 95)); seq = []
    for ds in sorted(P.dataset.unique()):
        base = None
        for ref in ("pooled", "bands", "age_adj"):
            for sc, df_ in (("regional_all37", "zphi_raw"), ("regional_temporal", "ratio"), ("regional_all37", "ratio")):
                _, s = ok_(ds, ref, sc, df_); h = V.hipp_ai.reindex(s.index).values; ez = np.array([gt[i]["ez"] for i in s.index])
                call = np.where(np.abs(h) >= th, np.where(h < 0, "L", "R"), np.where(s.values < 0, "L", "R")); okc = pd.Series(call == ez, index=s.index)
                row = dict(dataset=ds, reference=ref, scale=f"sequential_{sc}", definition=df_, n=len(s), sign_agree=int(okc.sum()),
                           balanced=round(float(0.5 * (okc[ez == "L"].mean() + okc[ez == "R"].mean())), 3), n_by_volume=int((np.abs(h) >= th).sum()))
                if ref == "pooled": base = {**(base or {}), (sc, df_): okc}
                g_, l_, p_ = _mcnemar(okc, base[(sc, df_)]); row.update(gained_vs_pooled=g_, lost_vs_pooled=l_, p_vs_pooled=p_); seq.append(row)
    S = pd.concat([S, pd.DataFrame(seq)], ignore_index=True)
    # the pre-specified voxel-wise cluster rule under the age-band reference: read from the chain run with band_policy 'specific'
    # (bash scripts/chalfont/run_chalfont_pipeline.sh tc specific -> external_chalfont/results_zscore_bands/), when it exists
    rule = age_reference_rule()
    if rule is not None:
        S = pd.concat([S, rule], ignore_index=True)
    S.to_csv(OUT / "age_reference.csv", index=False); P.to_csv(OUT / "age_reference_per_subject.csv", index=False)
    D = pd.DataFrame(diag); D.to_csv(OUT / "age_reference_diagnostics.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60)
    keep = S[S.scale.isin(["regional_temporal", "regional_all37", f"voxel8mm_all_t{T:g}"]) | S.scale.str.startswith("sequential")]
    print(keep[["dataset", "reference", "scale", "definition", "n", "sign_agree", "balanced", "thr", "n_called", "called_correct", "control_fp",
                "gained_vs_pooled", "lost_vs_pooled", "p_vs_pooled", "sign_changed", "spearman_with_pooled"]].to_string(index=False))
    print(D.T.to_string())
    if rule is not None:
        print(rule.dropna(axis=1, how="all").T.to_string())
    return S, D


# ----------------------------------------------------------------------------- driver
def select_split(dataset, n_rep=500, families=None):
    """Selection-corrected accuracy: choose the variant with the best balanced sign accuracy on a random half of the
    unilateral patients (stratified by side), score it on the other half.  families: definitions allowed (None = all)."""
    P = pd.read_csv(OUT / f"per_subject_{dataset}.csv"); P = P[P.role == "patient"]
    cfg = dataset_config.configure("chalfont" if dataset.startswith("chalfont") else dataset, perf_variant="tc", band_policy=None)
    gt = cfg.ground_truth(); P = P[P.id.map(lambda i: gt.get(i, {}).get("ez") in ("L", "R"))]
    if families is not None: P = P[P.definition.isin(families)]
    W = P.pivot_table(index="id", columns=["scale", "definition"], values="value")
    ez = np.array([gt[i]["ez"] for i in W.index]); C = (np.where(W.values < 0, "L", "R") == ez[:, None]) & np.isfinite(W.values)
    def bal(rows):
        l, r = rows & (ez == "L"), rows & (ez == "R")
        return 0.5 * (C[l].mean(0) + C[r].mean(0))
    rr = np.random.default_rng(7); iL, iR = np.flatnonzero(ez == "L"), np.flatnonzero(ez == "R"); out = []
    for _ in range(n_rep):
        a = np.zeros(len(ez), bool); a[rr.choice(iL, len(iL) // 2, replace=False)] = True; a[rr.choice(iR, len(iR) // 2, replace=False)] = True
        ba, bb = bal(a), bal(~a); j = int(np.argmax(ba))
        out.append((ba[j], bb[j], "/".join(W.columns[j])))
    O = pd.DataFrame(out, columns=["train_best", "test_of_best", "variant"])
    full = bal(np.ones(len(ez), bool)); jb = int(np.argmax(full))
    return dict(dataset=dataset, families="all" if families is None else "+".join(families), n_variants=W.shape[1], n=len(ez),
                best_variant_full="/".join(W.columns[jb]), best_balanced_full=round(float(full[jb]), 3),
                train_best_mean=round(float(O.train_best.mean()), 3), heldout_of_best_mean=round(float(O.test_of_best.mean()), 3),
                heldout_ci=f"{O.test_of_best.quantile(0.025):.2f}-{O.test_of_best.quantile(0.975):.2f}",
                most_chosen=O.variant.value_counts().index[0], most_chosen_share=round(float(O.variant.value_counts().iloc[0] / n_rep), 2))


def setup(dataset, flow=False, verbose=True):
    """Cohort set-up shared by run() and index_cascade(): config, features, labels, patients, bands, controls."""
    cfg = dataset_config.configure(dataset, perf_variant="tc", band_policy=None)
    feat = BASE / "v2_features" / (cfg.name + ("_flow" if flow else ""))
    gt = cfg.ground_truth()
    patients = [p for p in cfg.patient_ids() if (feat / f"{p}.npz").exists()]
    bands = [g for g in cfg.available_groups() if len(cfg.control_ids(g)) >= 10]
    if cfg.is_inhouse:
        bands = ["FM_20_39", "FM_40_59", "FM_60_79"]
    else:
        bands = [g for g in bands if cfg._is_all_ages(g)] or bands[:1]
    ctrl_ids = {b: [c for c in cfg.control_ids(b) if (feat / f"{c}.npz").exists()] for b in bands}

    def band_of(pid):
        if not cfg.is_inhouse:
            return bands[0]
        for f in glob.glob(str(BASE / "results_zscore" / "patients" / pid / f"{pid}_vs_*_summary.json")):
            m = re.search(r"_vs_(FM_\d+_\d+)_summary", f)
            if m and m.group(1) in bands:
                return m.group(1)
        return None
    pband = {p: band_of(p) for p in patients}; patients = [p for p in patients if pband[p]]
    if verbose:
        print(f"dataset={cfg.name} bands={ {b: len(v) for b, v in ctrl_ids.items()} } patients={len(patients)} "
              f"unilateral={sum(gt.get(p, {}).get('ez') in ('L', 'R') for p in patients)}", flush=True)
    return cfg, feat, gt, patients, pband, bands, ctrl_ids


def run(dataset, rows, identity_all, flow=False):
    cfg, feat, gt, patients, pband, bands, ctrl_ids = setup(dataset, flow)
    per_subject = []; identity = {}
    regional(cfg, feat, gt, patients, pband, bands, ctrl_ids, rows, per_subject, identity)
    print("  regional done", flush=True)
    voxel(cfg, feat, gt, patients, pband, bands, ctrl_ids, rows, per_subject, identity)
    print("  voxel done", flush=True)
    name = cfg.name + ("_flow" if flow else "")
    for r in rows:
        if r["dataset"] == cfg.name and flow: r["dataset"] = name
    for r in per_subject: r["dataset"] = name
    pd.DataFrame(per_subject).to_csv(OUT / f"per_subject_{name}.csv", index=False)
    identity_all[name] = {k: v for k, v in identity.items() if not k.startswith("_")}



# ----------------------------------------------------------------------------- index cascade (2026-12-09)
# Question (user goal): of the 15 regional indices of src/calculator.py, take the best three of the in-house ranking
# (scripts/per_index_discrimination.py -> manuscript Table S2: weaker side first, then balanced accuracy, then AUC) and carry
# each of them, beside the planned LI, through every later stage on both cohorts.  The three are selected on the 13 in-house
# patients only, so the external cohort is a held-out test of that selection.
#   kind   = the index as a regional asymmetry-first form (referenced to the controls afterwards)
#   zfirst = the same shape applied after each side was referenced to the controls.  Glass's delta has no z-first form of its
#            own: it standardizes L - R by the within-region voxel SD, and once each side is a z-score the difference z_L - z_R is
#            the standardized difference (by the between-subject control SD: an analogy, not an identity), so its stage 3-4 rows
#            are the rows of the simple difference and are marked as shared
#   voxel  = the same shape per voxel and mirror on the 8-mm maps (None: needs a within-region dispersion, undefined per voxel)
CASCADE = {
    "laterality_index":      dict(kind="ratio", zfirst="zphi_raw",  voxel="ratio", label="LI = (L - R)/(L + R)"),
    "glass_delta_asymmetry": dict(kind="glass", zfirst="zdiff_raw", voxel=None,    label="Glass's delta = (L - R)/s_R"),
    "simple_difference":     dict(kind="diff",  zfirst="zdiff_raw", voxel="diff",  label="difference = L - R"),
    "ratio":                 dict(kind="lr",    zfirst="zplr_raw",  voxel="lr",    label="ratio = L/R"),
    "cv_ratio":              dict(kind="cvr",   zfirst=None,        voxel=None,    label="CV ratio = CV_L/CV_R"),
    "zscore_asymmetry":      dict(kind="zli",   zfirst=None,        voxel=None,    label="within-patient z of LI"),
}
REFERENCE_INDEX = "laterality_index"
SIGNLESS = {"absolute_asymmetry_index", "hyperperfusion_ratio"}     # magnitude only: the sign names no side, so they cannot be carried
ZERO_SUM = {"zscore_asymmetry"}        # standardized within the subject: its mean over all pairs is identically zero (no all-pairs statistic)
AGG_SCORES = ["signed_weighted_li", "temporal_signed_li", "mesial_temporal_li", "mean_li", "anatomically_weighted", "temporal_focused_score"]


def _mcnemar(a_ok, b_ok):
    from scipy.stats import binomtest
    n10, n01 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    return n10, n01, round(float(binomtest(n10, n10 + n01, 0.5).pvalue), 3) if n10 + n01 else 1.0


def cascade_selection():
    """Stage 0: the in-house ranking of the 15 indices (Table S2).  Returns (table, top three by the table's order, top three by AUC)."""
    T = pd.read_csv(BASE / "ez_analysis_mdt/per_index_performance_exclude.csv")
    top = list(T["index"].head(3))
    top_auc = list(T.sort_values("auc", ascending=False, kind="stable")["index"].head(3))
    return T.set_index("index"), top, top_auc


def cascade_selection_stability():
    """Leave one in-house patient out and repeat the ranking (orientation, Youden cut, order by weaker side / balanced accuracy / AUC,
    as scripts/per_index_discrimination.py): how often do the same three indices lead?  Returns (folds with the full-sample top three,
    list of the top three per fold)."""
    import importlib.util
    from sklearn.metrics import roc_auc_score
    s = importlib.util.spec_from_file_location("per_index", BASE / "scripts/per_index_discrimination.py"); pi = importlib.util.module_from_spec(s); s.loader.exec_module(pi)
    pids = [p for p, info in pi.EZ_GROUND_TRUTH.items() if info["ez"] in ("L", "R")]
    sc = {c: pi.patient_scores(c) for c in pi.INDEX_COLUMNS}
    pids = [p for p in pids if all(p in sc[c] for c in pi.INDEX_COLUMNS)]
    y_all = np.array([1 if pi.EZ_GROUND_TRUTH[p]["ez"] == "L" else 0 for p in pids])
    def top3(keep):
        rows = []
        for c in pi.INDEX_COLUMNS:
            y = y_all[keep]; v = np.array([sc[c][p] for p in pids])[keep]
            a = roc_auc_score(y, v); v = -v if (1 - a) > a else v; auc = max(a, 1 - a)
            sens, spec, *_ = pi.confusion(y, v, pi.youden_optimal_threshold(y, v))
            rows.append(dict(index=c, m=min(sens, spec), b=(sens + spec) / 2, auc=auc))
        return list(pd.DataFrame(rows).sort_values(["m", "b", "auc"], ascending=False, kind="stable")["index"].head(3))
    full = top3(np.ones(len(pids), bool)); folds = []
    for i in range(len(pids)):
        k = np.ones(len(pids), bool); k[i] = False; folds.append(top3(k))
    return sum(set(f) == set(full) for f in folds), full, dict(zip(pids, folds))


def cascade_aggregation(indices):
    """Stage 1 (in-house, no controls): each index in place of LI in the six signed aggregation scores of 05_roi_discrimination.py;
    in-sample oriented AUC and leave-one-out accuracy (orientation and Youden cut refitted in every fold, scripts/regional_loocv.py)."""
    import importlib.util, io, contextlib
    from sklearn.metrics import roc_auc_score
    def _load(name, path):
        s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
    loo = _load("regional_loocv", BASE / "scripts/regional_loocv.py"); sep = loo.sep
    with contextlib.redirect_stdout(io.StringIO()):
        module = sep.load_analyzer(); an = module.EZDiscriminatorMDT(); an.load_data()
    pids = [p for p in an.asymmetry_data if p in module.EZ_GROUND_TRUTH and module.get_ez_label(p, include_bilateral_as="exclude") is not None]
    y = np.array([1 if module.get_ez_label(p, include_bilateral_as="exclude") == "L" else 0 for p in pids])
    shift = {"ratio", "cv_ratio", "hyperperfusion_ratio"}             # centred on 1 (per_index_discrimination.SHIFT_BY_ONE)
    rows = []
    for ix in indices:
        for sc in AGG_SCORES:
            if ix in ZERO_SUM and sc == "mean_li":
                continue                                           # the mean of a within-subject z-score is zero: rounding noise only
            fn = getattr(an, sc); raw = []
            for p in pids:
                df = an.asymmetry_data[p].copy(); df["laterality_index"] = df[ix].astype(float) - (1.0 if ix in shift else 0.0)
                raw.append(fn(df))
            raw = np.asarray(raw, float)
            auc = max(roc_auc_score(y, raw), roc_auc_score(y, -raw)); ok = 0
            for i in range(len(y)):
                m = np.arange(len(y)) != i; sign, t_ = loo.fit(y[m], raw[m]); ok += int(int(sign * raw[i] >= t_) == y[i])
            rows.append(dict(index=ix, stage="1 aggregation score, no controls", dataset="inhouse", statistic=sc, n=len(y),
                             correct=ok, balanced=np.nan, auc=round(float(auc), 3), note="leave-one-out; AUC in-sample, oriented"))
    return rows


def index_cascade():
    """Carry the top three indices of the in-house ranking (and LI) through every later stage; write index_cascade*.csv."""
    SEL, top, top_auc = cascade_selection()
    carried = [REFERENCE_INDEX] + [i for i in top if i != REFERENCE_INDEX]
    extra = [i for i in top_auc if i not in carried and i in CASCADE]           # sensitivity: the ranking by AUC instead
    skipped = [i for i in top_auc if i not in CASCADE]
    assert all(i in CASCADE for i in carried), f"no downstream form for {[i for i in carried if i not in CASCADE]}"
    assert set(skipped) <= SIGNLESS, f"a signed index of the AUC ranking has no downstream form: {set(skipped) - SIGNLESS}"
    # every later stage reads a negative value as a left EZ.  For the three carried indices (and a priori for LI, whose in-house AUC is
    # 0.50) this is lower perfusion on the left, and it is the orientation the in-house ranking chose (`flipped`).  For the CV ratio the
    # same in-house orientation (lower CV_L/CV_R = left EZ) means HIGHER perfusion on the EZ side, because a lower mean raises the CV;
    # its rows therefore test the orientation selected in-house, and `correct_reversed` gives the count with the opposite sign.
    for i in carried[1:] + extra:
        assert bool(SEL.loc[i, "flipped"]), f"{i}: the in-house ranking did not choose 'negative = left'"
    n_same, full_top, fold_top = cascade_selection_stability(); assert full_top == top, (full_top, top)
    print(f"selection stability: the same three indices lead in {n_same} of {len(fold_top)} leave-one-out samples", flush=True)
    print(f"top three (weaker side, balanced accuracy, AUC): {top}\ntop three by AUC: {top_auc}  (carried as sensitivity: {extra}; "
          f"not carried, magnitude only: {skipped})", flush=True)
    rows = []
    for rank, ix in enumerate(SEL.index, 1):
        r = SEL.loc[ix]
        rows.append(dict(index=ix, stage="0 selection (in-house ranking)", dataset="inhouse", statistic="magnitude-weighted score, all pairs", n=int(r.n_patients),
                         correct=int(r.correct), balanced=round(float(r.balanced_accuracy), 3), auc=round(float(r.auc), 3),
                         note=f"rank {rank}; left {int(r.left_correct)}/{int(r.n_left)}, right {int(r.right_correct)}/{int(r.n_right)}; "
                              f"AUC CI {r.auc_ci_low:.2f}-{r.auc_ci_high:.2f}; in-sample cut"))
    rows.append(dict(index="(top three)", stage="0 selection stability (leave one patient out)", dataset="inhouse", statistic="same three indices lead",
                     n=len(fold_top), correct=n_same, note="; ".join(f"without {p}: {', '.join(f)}" for p, f in fold_top.items())))
    rows += cascade_aggregation(carried + extra)
    per = []
    V = pd.read_csv(BASE / "ez_analysis_mdt/audit/first_chalfont/volume_ai.csv").set_index("id")
    for ds, flow in (("inhouse", False), ("chalfont", False), ("chalfont", True)):
        cfg, feat, gt, patients, pband, bands, ctrl_ids = setup(ds, flow)
        name = cfg.name + ("_flow" if flow else "")
        reg_kinds = [CASCADE[i]["kind"] for i in carried + extra] + sorted({CASCADE[i]["zfirst"] for i in carried if CASCADE[i]["zfirst"]} | {"zpdiff_raw"})
        vox_kinds = [CASCADE[i]["voxel"] for i in carried if CASCADE[i]["voxel"]]
        sc_rows, ps = [], []
        regional(cfg, feat, gt, patients, pband, bands, ctrl_ids, sc_rows, ps, {}, kinds=reg_kinds)
        voxel(cfg, feat, gt, patients, pband, bands, ctrl_ids, sc_rows, ps, {}, kinds=vox_kinds)
        S = pd.DataFrame(sc_rows).set_index(["scale", "definition"]); P = pd.DataFrame(ps)
        P["dataset"] = name; per.append(P)
        ez = {p: gt.get(p, {}).get("ez") for p in patients}
        def vals(scale, kind, role="patient"):
            ps_scale = scale[:-len(f"_t{T:g}")] if scale.startswith("voxel8mm") and scale.endswith(f"_t{T:g}") else scale   # voxel(): t = 2 keeps its old name
            v = P[(P.scale == ps_scale) & (P.definition == kind) & (P.role == role)].set_index("id").value
            assert len(v), (scale, kind, role); return v
        def right(scale, kind):
            v = vals(scale, kind); v = v[[ez[i] in ("L", "R") for i in v.index]]
            return pd.Series(np.where(v < 0, "L", "R") == np.array([ez[i] for i in v.index]), index=v.index) & np.isfinite(v)
        def add(ix, stage, scale, kind, ref_kind, note=None):
            r = S.loc[(scale, kind)]; g, l, pv = _mcnemar(right(scale, kind), right(scale, ref_kind)) if kind != ref_kind else (0, 0, 1.0)
            a, b = vals(scale, kind), vals(scale, ref_kind); b = b.reindex(a.index)          # all subjects with a side or not: agreement with LI
            rows.append(dict(index=ix, stage=stage, dataset=name, statistic=f"{scale}/{kind}", n=int(r.n), correct=int(r.sign_agree), balanced=float(r.balanced),
                             called=int(r.n_called), called_correct=int(r.called_correct), control_fp=float(r.control_fp), det_auc=float(r.det_auc),
                             gained_vs_li=g, lost_vs_li=l, p_vs_li=pv, correct_reversed=int(r.n) - int(r.sign_agree) if ix in extra else np.nan,
                             sign_agree_with_li=round(float(np.mean(np.sign(a) == np.sign(b))), 3), spearman_with_li=round(float(a.corr(b, method="spearman")), 3), note=note))
        def sequential(ix, scale, kind, ref_kind):
            """hippocampal volume asymmetry beyond the controls' 95th percentile decides, otherwise the sign of the statistic"""
            def call(kd):
                v = vals(scale, kd); v = v[[ez[i] in ("L", "R") for i in v.index]]; h = V.reindex(v.index).hipp_ai
                c = np.where(np.isfinite(h) & (np.abs(h) >= th), np.where(h < 0, "L", "R"), np.where(v < 0, "L", "R"))
                return pd.Series(c == np.array([ez[i] for i in v.index]), index=v.index)
            hc = V.reindex(vals(scale, kind, "loo_control").index).hipp_ai.dropna(); th = float(np.nanpercentile(np.abs(hc), 95))
            ok = call(kind); e = np.array([ez[i] for i in ok.index]); g, l, pv = _mcnemar(ok, call(ref_kind)) if kind != ref_kind else (0, 0, 1.0)
            shared = "; shared with simple_difference" if (ix == "glass_delta_asymmetry" and kind == CASCADE[ix]["zfirst"]) else ""
            rows.append(dict(index=ix, stage="4 hippocampal volume first, then the statistic", dataset=name, statistic=f"{scale}/{kind}", n=len(ok), correct=int(ok.sum()),
                             balanced=round(float(0.5 * (ok[e == "L"].mean() + ok[e == "R"].mean())), 3), gained_vs_li=g, lost_vs_li=l, p_vs_li=pv,
                             note=f"volume threshold {th:.3f}{shared}"))
        ref = CASCADE[REFERENCE_INDEX]
        for ix in carried + extra:
            c = CASCADE[ix]
            for st in ("temporal", "mesial", "all37"):
                if not (ix in ZERO_SUM and st == "all37"):
                    add(ix, "2 index first, then z against controls", f"regional_{st}", c["kind"], ref["kind"])
            if ix in extra:
                continue
            if c["zfirst"]:
                for st in ("temporal", "mesial", "all37"):
                    add(ix, "3 z of each side first, then the index shape", f"regional_{st}", c["zfirst"], ref["zfirst"],
                        note="shared with simple_difference" if ix == "glass_delta_asymmetry" else None)
            if not cfg.is_inhouse:
                for scale, kind, rk in (("regional_temporal", c["kind"], ref["kind"]), ("regional_all37", c["kind"], ref["kind"])) + \
                        ((("regional_all37", c["zfirst"], ref["zfirst"]),) if c["zfirst"] else ()):
                    sequential(ix, scale, kind, rk)
            if c["voxel"]:
                add(ix, "5 voxel-wise, 8-mm maps, hypoperfused z-mass", "voxel8mm_all_t2", c["voxel"], ref["voxel"])
        add("simple_difference", "3 z of each side first, then the index shape", "regional_all37", "zpdiff_raw", ref["zfirst"],
            note="difference of the control percentiles, P_L - P_R")
        print(f"  {name}: done", flush=True)
    C = pd.DataFrame(rows); C["carried"] = np.where(C["index"].isin(carried), "top 3 + LI", np.where(C["index"].isin(extra), "top by AUC (sensitivity)", "not carried"))
    C["label"] = C["index"].map(lambda i: CASCADE.get(i, {}).get("label", i))
    C.to_csv(OUT / "index_cascade.csv", index=False)
    pd.concat(per, ignore_index=True).to_csv(OUT / "index_cascade_per_subject.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
    show = C[C.carried != "not carried"][["index", "stage", "dataset", "statistic", "n", "correct", "balanced", "called", "called_correct", "auc", "gained_vs_li", "lost_vs_li", "p_vs_li",
                                          "correct_reversed", "sign_agree_with_li", "spearman_with_li"]]
    print(show.to_string(index=False))
    return C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="both")
    ap.add_argument("--flow", action="store_true", help="external cohort, plain Flow map features")
    ap.add_argument("--select-only", action="store_true", help="only the split-half selection on existing per_subject files")
    ap.add_argument("--cascade", action="store_true", help="carry the top three indices of the in-house ranking through every later stage")
    ap.add_argument("--age", action="store_true", help="external cohort: pooled reference vs 20-year age bands (as in-house) vs an age-adjusted reference")
    a = ap.parse_args()
    if a.select_only:
        return selection()
    if a.cascade:
        return index_cascade()
    if a.age:
        return age_reference()
    rows, identity = [], {}
    for ds in (["chalfont", "inhouse"] if a.dataset == "both" else [a.dataset]):
        run(ds, rows, identity, flow=a.flow and ds == "chalfont")
    S = pd.DataFrame(rows)
    if (OUT / "summary.csv").exists():  # keep the other dataset's rows (a one-dataset run used to drop them)
        old = pd.read_csv(OUT / "summary.csv"); S = pd.concat([old[~old.dataset.isin(S.dataset)], S], ignore_index=True)
    S.to_csv(OUT / "summary.csv", index=False)
    old = json.load(open(OUT / "identity_check.json")) if (OUT / "identity_check.json").exists() else {}
    old.update(identity); json.dump(old, open(OUT / "identity_check.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("\nidentity check (z with x200 vs x1):", identity)
    cols = ["dataset", "scale", "definition", "n", "sign_agree", "balanced", "n_called", "called_correct", "control_fp", "det_auc", "best_min_sens_spec"]
    print(S[cols].to_string(index=False))


def paired(dataset, a, b):
    """Exact McNemar on the sign calls of two (scale, definition) variants for the same unilateral patients."""
    from scipy.stats import binomtest
    P = pd.read_csv(OUT / f"per_subject_{dataset}.csv"); P = P[P.role == "patient"]
    cfg = dataset_config.configure("chalfont" if dataset.startswith("chalfont") else dataset, perf_variant="tc", band_policy=None); gt = cfg.ground_truth()
    def ok(v):
        s = P[(P.scale == v[0]) & (P.definition == v[1])].set_index("id").value
        s = s[[gt.get(i, {}).get("ez") in ("L", "R") for i in s.index]]
        return pd.Series(np.where(s < 0, "L", "R") == np.array([gt[i]["ez"] for i in s.index]), index=s.index)
    A_, B_ = ok(a), ok(b); j = A_.index.intersection(B_.index); A_, B_ = A_[j], B_[j]
    n10, n01 = int((A_ & ~B_).sum()), int((~A_ & B_).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return dict(dataset=dataset, a="/".join(a), b="/".join(b), n=len(j), a_correct=int(A_.sum()), b_correct=int(B_.sum()),
                a_only=n10, b_only=n01, p_mcnemar=round(float(p), 3))


def selection():
    fam = {"z-first": [d for d in Z_FIRST], "CBF-first": ["ratio", "logratio", "diff", "diff_gm"], "all": None}
    rows = []
    for ds in ("chalfont", "chalfont_flow", "inhouse"):
        if (OUT / f"per_subject_{ds}.csv").exists():
            for nm, f in fam.items():
                r = select_split(ds, families=f); r["families"] = nm; rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(OUT / "selection.csv", index=False)
    pd.set_option("display.width", 250); print(S.to_string(index=False))
    best = ("regional_all37", "zphi_raw")
    pr = [paired(ds, best, ref) for ds in ("chalfont", "chalfont_flow", "inhouse") if (OUT / f"per_subject_{ds}.csv").exists()
          for ref in (("regional_temporal", "ratio"), ("regional_all37", "ratio"), ("regional_all37", "zdiff_raw"))]
    # the same order of operations per voxel (8-mm maps, hypoperfused z-mass at |z| >= 2 in the 37-pair scope)
    pr += [paired(ds, ("voxel8mm_all", "zphi_raw"), ("voxel8mm_all", "ratio")) for ds in ("chalfont", "chalfont_flow", "inhouse")
           if (OUT / f"per_subject_{ds}.csv").exists()]
    pr = pd.DataFrame(pr); pr.to_csv(OUT / "paired.csv", index=False); print(pr.to_string(index=False))
    return S


if __name__ == "__main__":
    main()
