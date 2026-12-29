"""Brightness correction map on the polar grid (polar_pa.npy x polar_r.npy): differential extinction with tau = 0.27
(two-epoch disk photometry 17:41/17:52 UT; AERONET Zaragoza gives 0.32) plus the illumination gradient measured on the
solar disk at 17:52 UT minus its extinction part, fixed in the camera (alt-az) frame. Normalised to 1 in the region that set
the K-Cor calibration constant (PA 150-210, r < 1.5, valid K-Cor pixels). B_true = B_pipeline * corr.  -> polar_extcorr.npy"""
import numpy as np, json
TAU = 0.27
exec(open("diffext2.py").read().split("SECTS = ")[0])
d_al = R2 * np.cos(np.radians(P2 - PAZ)); d_pe = R2 * np.sin(np.radians(P2 - PAZ))
Xall = X_ky(H0 + R2 * RS_DEG * np.cos(np.radians(P2 - PAZ)))
ia = along_tot - TAU * dX52
lncorr = TAU * (Xall - np.median(X[ok & (R2 < 1.5)])) - (ia * d_al + perp_tot * d_pe)
refm = ok & (R2 < 1.5) & (P2 >= 150) & (P2 < 210)
corr = np.exp(lncorr - np.median(lncorr[refm])).astype(np.float32)
np.save("polar_extcorr.npy", corr)
json.dump({"tau": TAU, "instrumental_along_zenith_ln_per_Rsun": float(ia), "instrumental_perp_ln_per_Rsun": float(perp_tot),
           "PA_zenith": PAZ, "corr_range": [float(corr.min()), float(corr.max())]}, open("polar_extcorr.json", "w"), indent=1)
print("saved", corr.shape, corr.min(), corr.max())
