"""Photometric calibration on the solar disk from the 19:52:52 CEST video (1 ms, gain 254, Solarix filter).

Model of the observed image (absolute linear L per 1 ms, i.e. stack + border level):
    Y_abs(x) = D(x) + [D * K](x) + s0
  D   = direct (unscattered) light of the uncovered, limb-darkened disk,
        D(x) = C1 * I(mu)/<I>  with  I(mu)/I(1) = 1 - u (1-mu) - v (1-mu)^2,  <I>/I(1) = 1 - u/3 - v/6
        so C1 is the count rate per pixel for the mean solar brightness B_sun (L/ms per B_sun at 19:52).
  K   = wide scattering kernel A (theta/100")^-alpha for theta >= theta_c (30"), zero inside (core part of D)
  s0  = uniform sky/offset term
The halo D*K is fitted on the occulting Moon (inside the solar disk) and outside the Sun; D is then fitted on
the visible disk with margins from both limbs. Iterated 3 times. Results -> disk/disk_calib.json
Plate scale from the fitted solar radius (947.1" at 17:52:52 UT, DE440 topocentric).
"""
import numpy as np, json, os
from scipy import ndimage, optimize, signal
import sys; D_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1] if len(sys.argv) > 1 else "disk")
Y = np.load(os.path.join(D_, "disk_stack.npy")).astype(np.float64)
geo = json.load(open(os.path.join(D_, "disk_geom.json")))
bg0 = geo["border_background_L"]; Yabs = Y + bg0
S, M = geo["sun"], geo["moon"]
RSUN_AS = 947.1
scale = RSUN_AS / S["r"]                         # arcsec per pixel at 19:52
H, W = Y.shape
# ---- downsampled working grid (factor f) ----
f = 8
Yd = Yabs[:H // f * f, :W // f * f].reshape(H // f, f, W // f, f).mean((1, 3))
h, w = Yd.shape
yy, xx = (np.mgrid[0:h, 0:w] + 0.5) * f - 0.5
rs = np.hypot(xx - S["x"], yy - S["y"]) / S["r"]
rm = np.hypot(xx - M["x"], yy - M["y"]) / M["r"]
mu = np.sqrt(np.clip(1 - rs ** 2, 0, 1))
vis = (rs < 1) & (rm > 1)
marg_px = 40.0                                     # margin from both limbs (blur ~25")
fit_disk = (rs < 1 - marg_px / S["r"]) & (rm > 1 + marg_px / M["r"])
on_moon = (rm < 1 - marg_px / M["r"]) & (rs < 1 - marg_px / S["r"])
outside = (rs > 1 + marg_px / S["r"]) & (rs < 2.8)
# kernel on a grid twice the image size (FFT convolution with zero padding)
ky, kx = np.mgrid[-h:h + 1, -w:w + 1] * f
th = np.hypot(kx, ky) * scale                      # arcsec
def kernel(A, alpha, thc=30.0):
    K = np.where(th >= thc, A * (np.maximum(th, thc) / 100.0) ** (-alpha), 0.0)
    return K * (f * f)                              # per coarse pixel (fine-pixel kernel integrated over f x f)
def law(mu, u, v): return 1 - u * (1 - mu) - v * (1 - mu) ** 2
def disk_model(C1, u, v):
    return np.where(vis, C1 * law(mu, u, v) / (1 - u / 3 - v / 6), 0.0)
def halo(src, A, alpha):
    return signal.fftconvolve(src, kernel(A, alpha), mode="same")
# initial: direct disk = observed on the visible disk
C1, u, v = np.median(Yd[fit_disk & (mu > 0.6) & (mu < 0.75)]), 0.6, 0.0
A, alpha, s0 = 1e-6, 1.5, 0.0
hist = []
for it in range(4):
    src = disk_model(C1, u, v)
    # fit halo parameters (A, alpha, s0) on the Moon and outside the Sun; log-parameter for A
    sel = on_moon | outside
    wts = 1.0 / np.maximum(Yd[sel], 50.0)          # relative residuals
    def res_h(p):
        Hh = halo(src, np.exp(p[0]), p[1])
        return (Hh[sel] + p[2] - Yd[sel]) * wts
    sol = optimize.least_squares(res_h, [np.log(A), alpha, s0], x_scale=[1, 0.1, 50.0], max_nfev=200)
    A, alpha, s0 = float(np.exp(sol.x[0])), float(sol.x[1]), float(sol.x[2])
    Hh = halo(src, A, alpha)
    # fit the direct disk on the visible pixels
    def res_d(p):
        return (disk_model(p[0], p[1], p[2])[fit_disk] + Hh[fit_disk] + s0 - Yd[fit_disk]) / Yd[fit_disk]
    sd = optimize.least_squares(res_d, [C1, u, v], max_nfev=200)
    C1, u, v = map(float, sd.x)
    frac_halo_centre = float(np.median((Hh + s0)[fit_disk & (mu > 0.95)] / Yd[fit_disk & (mu > 0.95)]))
    ktot = float(kernel(A, alpha).sum() / (f * f) * 1.0)   # integral of the kernel over the grid area (fraction of light)
    hist.append({"iter": it, "A": A, "alpha": alpha, "s0": s0, "C1": C1, "u": u, "v": v,
                 "halo_fraction_disk_centre": frac_halo_centre, "kernel_integral_within_grid": ktot,
                 "rms_rel_disk": float(np.sqrt(np.mean(sd.fun ** 2))), "rms_rel_halo": float(np.sqrt(np.mean(sol.fun ** 2)))})
    print(hist[-1], flush=True)
# variants for the systematic error: no halo removal (upper bound) and halo fitted only on the Moon
res_simple = float(np.median((Yd / (law(mu, u, v) / (1 - u / 3 - v / 6)))[fit_disk & (mu > 0.6) & (mu < 0.75)]))
# halo on the Moon only
selm = on_moon
def res_m(p):
    Hm = halo(disk_model(C1, u, v), np.exp(p[0]), p[1]); return (Hm[selm] + p[2] - Yd[selm]) / Yd[selm]
sm = optimize.least_squares(res_m, [np.log(A), alpha, s0], x_scale=[1, 0.1, 50.0], max_nfev=200)
Hm = halo(disk_model(C1, u, v), np.exp(sm.x[0]), sm.x[1])
def res_dm(p):
    return (disk_model(p[0], p[1], p[2])[fit_disk] + Hm[fit_disk] + sm.x[2] - Yd[fit_disk]) / Yd[fit_disk]
sdm = optimize.least_squares(res_dm, [C1, u, v], max_nfev=200)
# empirical limb-darkening check: observed direct brightness vs mu in bins
dirobs = Yd - Hh - s0
bins = np.linspace(0.1, 1.0, 19)
ld = []
for a, b in zip(bins[:-1], bins[1:]):
    m = fit_disk & (mu >= a) & (mu < b)
    if m.sum() > 30:
        ld.append({"mu": float((a + b) / 2), "I_over_mean": float(np.median(dirobs[m]) / C1), "n": int(m.sum())})
out = {"plate_scale_arcsec_per_px_1952": scale, "sun_radius_px": S["r"], "C1_L_per_ms_per_Bsun_1952": C1,
       "limb_darkening_quadratic": {"u": u, "v": v, "I_limb_over_I_centre": float(law(0.0, u, v))},
       "halo": {"A": A, "alpha": alpha, "s0": s0}, "iterations": hist,
       "variant_no_halo_removal_C1": res_simple,
       "variant_halo_fit_on_moon_only": {"C1": float(sdm.x[0]), "u": float(sdm.x[1]), "v": float(sdm.x[2]),
                                         "A": float(np.exp(sm.x[0])), "alpha": float(sm.x[1]), "s0": float(sm.x[2])},
       "limb_darkening_binned": ld,
       "notes": "C1 = count rate (L per 1 ms exposure, 16-bit linear luminance scale) per fine pixel for the mean solar brightness, "
                "direct light only, at 17:52:52 UT (true altitude 13.25 deg), gain 254, through the Solarix film."}
json.dump(out, open(os.path.join(D_, "disk_calib.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("plate_scale_arcsec_per_px_1952", "C1_L_per_ms_per_Bsun_1952", "limb_darkening_quadratic", "halo",
                                      "variant_no_halo_removal_C1", "variant_halo_fit_on_moon_only")}, indent=1))
