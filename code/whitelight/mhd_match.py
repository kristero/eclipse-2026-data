"""Why does the eclipse K corona match the PSI MHD model (tB, 18:29 UT) poorly above ~1.8 Rsun?  (Fig. A.4)

Per radius band: azimuthal profile of log K (eclipse) and log tB (model) on common valid position angles; 60-deg running-mean
detrend (streamer-scale structure kept); normalised cross-correlation (NCC) at zero lag and best lag within +-10 deg.
Tests, each switched on separately:
  corr      eclipse brightness corrected for differential extinction + illumination gradient (polar_extcorr.npy)
  smooth    both profiles smoothed with a 2-deg Gaussian before the detrend (model has no fine rays)
  full      only position angles where the whole band is covered (removes columns crossing the coverage edge)
  lowbg     only position angles where the background model is < 50 % of the observed rate in the band
Diagnostics per band: coverage (deg), median background fraction bg/rate, median F/(K+F), fraction of K<=0 pixels,
and the median model/eclipse ratio by sector at 1.5, 1.8, 2.2 Rsun before and after the correction.
Output: mhd_match.json
"""
import numpy as np, json
from scipy import ndimage
import ne_atlas as NA, base as B
PA = np.load("polar_pa.npy"); RR = np.load("polar_r.npy")
Pp = np.load("polar_hdr6.npy"); Pbg = np.load("polar_bg.npy"); M = np.load("polar_psi_tB.npy"); CORR = np.load("polar_extcorr.npy")
DPA = PA[1] - PA[0]
F = NA.F_corona(RR[:, None], PA[None, :])
def Kmap(corr): return (Pp - Pbg) * (CORR if corr else 1.0) / B.C_CAL - F
def hp(x, ok, w=60.0):
    xx = np.where(ok, x, 0.0); k = int(round(w / DPA))
    num = ndimage.uniform_filter1d(xx, k, mode="wrap"); den = ndimage.uniform_filter1d(ok.astype(float), k, mode="wrap")
    return np.where(ok, x - num / np.maximum(den, 1e-6), np.nan)
def gsm(x, ok, sig_deg):
    s = sig_deg / DPA; xx = np.where(ok, x, 0.0)
    num = ndimage.gaussian_filter1d(xx, s, mode="wrap"); den = ndimage.gaussian_filter1d(ok.astype(float), s, mode="wrap")
    return np.where(ok, num / np.maximum(den, 1e-6), np.nan)
def ncc(o, m, maxlag=10.0):
    best = None; c0 = None
    for L in np.arange(-maxlag, maxlag + DPA / 2, DPA):
        mm = np.roll(m, int(round(L / DPA))); k = np.isfinite(o) & np.isfinite(mm)
        if k.sum() < 40: continue
        c = float(np.corrcoef(o[k], mm[k])[0, 1])
        if abs(L) < 1e-9: c0 = c
        if best is None or c > best[1]: best = (float(L), c)
    return c0, best
BANDS = ((1.3, 1.4), (1.4, 1.6), (1.6, 1.8), (1.8, 2.0), (2.0, 2.3), (2.3, 2.7))
out = {"bands": {}}
for (r0, r1) in BANDS:
    s = (RR >= r0) & (RR < r1); res = {}
    for corr in (False, True):
        K = Kmap(corr)[s]; Mb = M[s]; P = Pp[s]; G = Pbg[s]
        valid = np.isfinite(K) & (K > 0) & np.isfinite(Mb)
        colfrac = valid.mean(0)
        lo = np.nanmean(np.log(np.where(valid, K, np.nan)), axis=0); lm = np.nanmean(np.log(np.where(valid, Mb, np.nan)), axis=0)
        bgf = np.nanmedian(np.where(np.isfinite(P), G / P, np.nan), axis=0)
        Ff = np.nanmedian(np.where(valid, F[s] / (K + F[s]), np.nan), axis=0)
        variants = {"base": colfrac > 0.3, "full": colfrac > 0.99, "lowbg": (colfrac > 0.3) & (bgf < 0.5)}
        for vn, ok in variants.items():
            ok = ok & np.isfinite(lo) & np.isfinite(lm)
            for smooth in (False, True):
                o = gsm(lo, ok, 2.0) if smooth else lo; m = gsm(lm, ok, 2.0) if smooth else lm
                oh, mh = hp(o, ok), hp(m, ok)
                c0, best = ncc(oh, mh) if ok.sum() > 40 else (None, None)
                res[f"{'corr' if corr else 'raw'}|{vn}|{'smooth' if smooth else 'fine'}"] = {
                    "coverage_deg": float(ok.sum() * DPA), "ncc_zero": c0, "best_lag_deg": None if best is None else best[0],
                    "ncc_best": None if best is None else best[1],
                    "rms_obs_hp": float(np.nanstd(oh)) if ok.sum() else None, "rms_model_hp": float(np.nanstd(mh)) if ok.sum() else None}
        res["diag_" + ("corr" if corr else "raw")] = {
            "median_bg_fraction": float(np.nanmedian(bgf[colfrac > 0.3])), "median_F_fraction": float(np.nanmedian(Ff[colfrac > 0.3])),
            "frac_K_nonpositive": float(((Kmap(corr)[s] <= 0) & np.isfinite(Kmap(corr)[s])).sum() / max(np.isfinite(Kmap(corr)[s]).sum(), 1)),
            "PA_covered_ranges": None}
    # which position angles are covered (for the outer bands)
    K = Kmap(True)[s]; cov = (np.isfinite(K) & (K > 0)).mean(0) > 0.3
    edges = np.flatnonzero(np.diff(np.r_[0, cov.astype(int), 0]))
    res["covered_PA_ranges"] = [(float(PA[a]), float(PA[min(b, len(PA)) - 1])) for a, b in zip(edges[::2], edges[1::2])]
    out["bands"][f"{r0}-{r1}"] = res
# model / eclipse brightness ratio by sector
SECT = {"S hole": (185, 215), "SE str": (146, 158), "W str": (255, 285), "NW str": (305, 335), "NE": (20, 45), "N pole": (345, 15)}
def insect(a, b): return ((PA >= a) & (PA < b)) if a < b else ((PA >= a) | (PA < b))
rat = {}
for name, (a, b) in SECT.items():
    row = {}
    for r in (1.5, 1.8, 2.2):
        i = np.abs(RR - r) < 0.03
        for corr in (False, True):
            K = Kmap(corr)[i][:, insect(a, b)]; Mb = M[i][:, insect(a, b)]
            ok = np.isfinite(K) & (K > 0)
            row[f"{r}|{'corr' if corr else 'raw'}"] = float(np.nanmedian(Mb[ok] / K[ok])) if ok.mean() > 0.5 else None
    rat[name] = row
out["model_over_eclipse_by_sector"] = rat
json.dump(out, open("mhd_match.json", "w"), indent=1)
for band, res in out["bands"].items():
    print(f"\n== {band} Rsun  covered: {[(round(a),round(b)) for a,b in res['covered_PA_ranges']]}")
    print("   diag raw ", {k: round(v, 3) for k, v in res["diag_raw"].items() if isinstance(v, float)})
    print("   diag corr", {k: round(v, 3) for k, v in res["diag_corr"].items() if isinstance(v, float)})
    for k, v in res.items():
        if "|" in k and v["ncc_zero"] is not None:
            print(f"   {k:22s} cov {v['coverage_deg']:5.0f}  NCC0 {v['ncc_zero']:+.2f}  best {v['ncc_best']:+.2f} at {v['best_lag_deg']:+.1f}  rms obs/model {v['rms_obs_hp']:.2f}/{v['rms_model_hp']:.2f}")
print("\nmodel/eclipse by sector:")
for k, v in rat.items(): print(" ", k, {kk: (round(vv, 2) if vv else None) for kk, vv in v.items()})
