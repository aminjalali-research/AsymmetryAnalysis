"""Noise budget of the voxel-wise AI normative model (FM_40_59 band): control SD of AI
in GM / hippocampus / temporal cortex -> asymmetry (%) needed to reach |zAI|=4; floor
fraction; and the same SD after 6-mm Gaussian smoothing of perfusion (20 controls)."""
import numpy as np, nibabel as nib, json, sys
from scipy import ndimage
from pathlib import Path
B=Path('results_zscore'); G='FM_40_59'
sd=nib.load(str(B/'asymmetry/groups'/G/'sd_asymmetry.nii.gz')).get_fdata(dtype=np.float32)
meanai=nib.load(str(B/'asymmetry/groups'/G/'mean_asymmetry.nii.gz')).get_fdata(dtype=np.float32)
bm=nib.load(str(B/'asymmetry/groups'/G/'brain_mask.nii.gz')).get_fdata().astype(bool)
parc=nib.load(str(B/'groups'/G/'consensus_parcellation.nii.gz')).get_fdata().astype(np.int32)
meta=json.load(open(B/'asymmetry/groups'/G/'metadata.json')); print("metadata:",{k:v for k,v in meta.items() if k!='subject_ids'})
ctx=((parc>=1000)&(parc<=1035))|((parc>=2000)&(parc<=2035)); sub=np.isin(parc,[10,49,17,53,18,54])
gm=(ctx|sub)&bm
hip=np.isin(parc,[17,53])&bm; amy=np.isin(parc,[18,54])&bm
temp=np.isin(parc,[1006,1007,1009,1015,1016,1030,1033,1034,2006,2007,2009,2015,2016,2030,2033,2034])&bm
def rep(name,m):
    v=sd[m]; q=np.percentile(v,[10,25,50,75,90]); print(f"{name:14} n={m.sum():9,} SD%AI p10/25/50/75/90 = {q.round(1)}  at_floor(5%)={100*(v<=5.001).mean():.1f}%  |AI| for z=4 (median) = {4*q[2]:.0f}%  |mean AI| median={np.median(np.abs(meanai[m])):.1f}%")
for n,m in [('brain',bm),('GM(37ROI)',gm),('hippocampus',hip),('amygdala',amy),('temporal ctx',temp)]: rep(n,m)

def zfirst_budget():
    """z first, then asymmetry (deck slide 6 proposal, 2026-12-09), native 0.8 mm, all controls of the band.
    Per voxel pair (left voxel v, mirror v~), leave-one-out perfusion z of each control:
      dz = z(v) - z(v~)                    control SD -> asymmetry needed for a second-level z of 4:
                                           a fraction f less flow on one side moves dz by f / CV(v), so f = 4 SD(dz) CV
      ratio = (z(v) - z(v~))/(z(v) + z(v~)) literal form: share of control pairs with |z + z~| < 0.25 (ratio > 4 |dz|)
                                           and with z + z~ < 0 (sign of the index inverted)."""
    ids = meta["subject_ids"]; n = len(ids); nx = sd.shape[0]
    leftside = np.zeros(sd.shape, bool); leftside[nx // 2 + 1:] = True   # template x step negative: index 0 = right
    masks = {"GM(37ROI)": gm & leftside, "hippocampus": hip & leftside, "temporal ctx": temp & leftside}
    allm = np.zeros(sd.shape, bool)
    for m in masks.values(): allm |= m
    idx = np.flatnonzero(allm); midx = np.flatnonzero(np.flip(allm, 0))   # same pairs, mirror side, same order after flip
    XL = np.zeros((n, idx.size), np.float32); XR = np.zeros((n, idx.size), np.float32)
    for i, s in enumerate(ids):
        p = nib.load(f"symreg/sym_perf/{s}_perf_sym.nii.gz").get_fdata(dtype=np.float32)
        XL[i] = p.ravel()[idx]; XR[i] = np.flip(p, 0).ravel()[idx]
        if (i + 1) % 10 == 0: print(f"  loaded {i+1}/{n}", flush=True)
    del midx
    ok = (XL > 0) & (XR > 0)
    def loo_z(X):
        X = X.astype(np.float64); V = ok
        S = np.where(V, X, 0).sum(0); SS = np.where(V, X * X, 0).sum(0); C = V.sum(0)
        Sm = S - np.where(V, X, 0); SSm = SS - np.where(V, X * X, 0); Cm = C - V
        m = Sm / np.maximum(Cm, 1); var = (SSm - Cm * m * m) / np.maximum(Cm - 1, 1)
        z = np.where(V & (Cm >= 10), (X - m) / np.sqrt(np.maximum(var, 1e-12)), np.nan)
        return z, S / np.maximum(C, 1), np.sqrt(np.maximum((SS - C * (S / np.maximum(C, 1)) ** 2) / np.maximum(C - 1, 1), 0))
    zL, muL, sdL = loo_z(XL); zR, _, _ = loo_z(XR)
    dz = zL - zR; ssum = zL + zR
    with np.errstate(divide="ignore", invalid="ignore"): ratio = dz / ssum
    sd_dz = np.nanstd(dz, 0, ddof=1); cv = sdL / np.maximum(muL, 1e-6)
    rho = np.array([np.nan] * idx.size)
    zc = (zL - np.nanmean(zL, 0)) * (zR - np.nanmean(zR, 0))
    rho = np.nanmean(zc, 0) / (np.nanstd(zL, 0) * np.nanstd(zR, 0))
    sel = {k: np.isin(idx, np.flatnonzero(m)) for k, m in masks.items()}
    ai_sd = sd.ravel()[idx]
    out = []
    for k, s_ in sel.items():
        r = ratio[:, s_]; fin = np.isfinite(r)
        q = np.nanpercentile(r[fin], [25, 75]) if fin.any() else [np.nan, np.nan]
        row = dict(region=k, pairs=int(s_.sum()), controls=n,
                   cv_cbf_median=float(np.nanmedian(cv[s_])), rho_zL_zR_median=float(np.nanmedian(rho[s_])),
                   sd_dz_median=float(np.nanmedian(sd_dz[s_])),
                   asym_needed_z4_pct_median=float(np.nanmedian(400 * sd_dz[s_] * cv[s_])),
                   asym_needed_z2_pct_median=float(np.nanmedian(200 * sd_dz[s_] * cv[s_])),
                   ai_path_sd_median=float(np.median(ai_sd[s_])), ai_path_needed_z4_pct=float(4 * np.median(ai_sd[s_])),
                   ratio_denominator_small_pct=float(100 * np.nanmean(np.abs(ssum[:, s_]) < 0.25)),
                   ratio_sign_inverted_pct=float(100 * np.nanmean(ssum[:, s_] < 0)),
                   ratio_iqr_sd=float((q[1] - q[0]) / 1.349), ratio_abs_gt_10_pct=float(100 * np.nanmean(np.abs(r[fin]) > 10)))
        out.append(row); print(row, flush=True)
    import pandas as pd
    o = Path("ez_analysis_mdt/audit/ai_definitions"); o.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(o / f"zfirst_noise_budget_{G}.csv", index=False); print("->", o / f"zfirst_noise_budget_{G}.csv")


if len(sys.argv) > 1 and sys.argv[1] == "zfirst":
    zfirst_budget(); sys.exit(0)

# smoothing experiment: 20 controls, Welford on AI from unsmoothed vs 6-mm smoothed perfusion
import sys as _s; FW=float(_s.argv[1]) if len(_s.argv)>1 else 6.0; ids=meta["subject_ids"][:20]; sig=FW/2.3548/0.8
acc={k:[np.zeros(sd.shape,np.float64),np.zeros(sd.shape,np.float64),np.zeros(sd.shape,np.int32)] for k in ('raw','sm6')}
def ai_of(p):
    L=p.astype(np.float64); R=np.flip(L,0); v=(L>0)&(R>0); ai=np.zeros_like(L); ai[v]=100*(L[v]-R[v])/((L[v]+R[v])/2); return ai,v
for i,s in enumerate(ids):
    p=nib.load(f'symreg/sym_perf/{s}_perf_sym.nii.gz').get_fdata(dtype=np.float32)
    psm=ndimage.gaussian_filter(np.where(p>0,p,0).astype(np.float32),sig)
    # renormalise smoothing by mask to limit edge dilution
    w=ndimage.gaussian_filter((p>0).astype(np.float32),sig); psm=np.where(w>0.5,psm/np.maximum(w,1e-6),0)
    for k,arr in (('raw',p),('sm6',psm)):
        ai,v=ai_of(arr); S,SS,C=acc[k]; S[v]+=ai[v]; SS[v]+=ai[v]**2; C[v]+=1
    print(f"  {i+1}/{len(ids)} {s}",flush=True)
for k in ('raw','sm6'):
    S,SS,C=acc[k]; ok=C>=10; m=np.where(ok,S/np.maximum(C,1),0); var=np.where(ok,SS/np.maximum(C,1)-m**2,0); s_=np.sqrt(np.maximum(var,0))
    for n,msk in [('GM(37ROI)',gm),('hippocampus',hip),('temporal ctx',temp)]:
        v=s_[msk&ok]; print(f"{k:4} {n:13} SD%AI median={np.median(v):.1f} p25={np.percentile(v,25):.1f} p75={np.percentile(v,75):.1f} -> |AI| for z=4: {4*np.median(v):.0f}%")
