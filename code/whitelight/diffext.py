"""Differential atmospheric extinction across the corona at totality (Sun at 6.68 deg true altitude).

Hypothesis: the northern corona looks too bright relative to K-Cor because it was higher in the sky
(the zenith lies at solar PA 32.9 deg) and its light crossed less atmosphere.
Per polar pixel (PA, r):  C(PA, r) = (rate - background) / (K-Cor pB / p_BA(r) + F(r))     [L/ms per 1e-9 B_sun]
  (same recipe as the K-Cor calibration; F = Allen 0.0532e-6/0.77 r^-2.5 in mean-brightness units)
Altitude of the pixel: h = h_sun + r * Rsun_deg * cos(PA - PA_zenith)   (Rsun = 947.1" = 0.26308 deg; small-angle)
Airmass X(h): Kasten & Young (1989).  Model: ln C = ln C0 - tau * (X - X0).
Fits tau on 4-deg x 0.05 Rsun bin medians (unsaturated, K-Cor pB > 2e-8, r 1.15-1.70) and reports
the cosine phase test, the residual N/S ratio after correction, and the tau needed for the observed N/S ratio.
Output: diffext.json
"""
import numpy as np, json
import thomson as T
PA = np.load("polar_pa.npy"); RR = np.load("polar_r.npy")
Pp = np.load("polar_hdr6.npy"); Pbg = np.load("polar_bg.npy"); Kp = np.load("polar_kcor_pb.npy")
zen = json.load(open("zenith_pa.json"))["totality"]
PAZ, H0 = zen["PA_zenith_solar"], zen["alt"]
RS_DEG = 947.1 / 3600.0
rg = np.linspace(1.0, 4, 200); pp, tt = T.los(T.ne_BA, rg); p_of_r = np.interp(RR, rg, pp / tt)
F = 1e-6 * 0.0532 / 0.77 * RR ** -2.5
def X_ky(h): return 1.0 / (np.sin(np.radians(h)) + 0.50572 * (h + 6.07995) ** -1.6364)
P2, R2 = np.meshgrid(PA, RR)
I = Pp - Pbg
KB = Kp / p_of_r[:, None] + F[:, None]
C = I / (KB * 1e9)
ok = np.isfinite(C) & (Kp > 2e-8) & (I > 0) & (R2 >= 1.15) & (R2 <= 1.70)
h = H0 + R2 * RS_DEG * np.cos(np.radians(P2 - PAZ))
X = X_ky(h)
# bin medians
rows = []
for a in np.arange(0, 360, 4):
    for r0 in np.arange(1.15, 1.70, 0.05):
        m = ok & (P2 >= a) & (P2 < a + 4) & (R2 >= r0) & (R2 < r0 + 0.05)
        if m.sum() >= 20:
            rows.append((a + 2, r0 + 0.025, float(np.median(C[m])), float(np.median(X[m])), int(m.sum())))
rows = np.array(rows)
lnC, Xb = np.log(rows[:, 2]), rows[:, 3]
A = np.c_[np.ones(len(Xb)), Xb]
coef, *_ = np.linalg.lstsq(A, lnC, rcond=None)
tau = -coef[1]
res = lnC - A @ coef
# bootstrap over PA (blocks of 20 deg) for the tau uncertainty
rng = np.random.default_rng(1)
blocks = (rows[:, 0] // 20).astype(int); ub = np.unique(blocks); taus = []
for _ in range(500):
    pick = rng.choice(ub, len(ub)); idx = np.concatenate([np.where(blocks == b)[0] for b in pick])
    c_, *_ = np.linalg.lstsq(A[idx], lnC[idx], rcond=None); taus.append(-c_[1])
# free-phase cosine fit of ln C vs PA at fixed r-bins (to compare the best phase with the zenith PA)
cosfit = {}
for phase in np.arange(0, 360, 1.0):
    pass
B = np.c_[np.ones(len(rows)), np.cos(np.radians(rows[:, 0])) * rows[:, 1], np.sin(np.radians(rows[:, 0])) * rows[:, 1]]
cb, *_ = np.linalg.lstsq(B, lnC, rcond=None)
phase_best = float(np.degrees(np.arctan2(cb[2], cb[1])) % 360); amp_per_r = float(np.hypot(cb[1], cb[2]))
# sector C before/after the extinction correction (correct C to the airmass of the south calibration region)
SECT = {"S coronal hole": (185, 215), "SE streamer": (146, 158), "SW": (225, 262), "W streamer": (255, 285),
        "NW streamer": (305, 335), "NE": (20, 45), "N polar region": (345, 15)}
def insect(a, b): return ((P2 >= a) & (P2 < b)) if a < b else ((P2 >= a) | (P2 < b))
cal = ok & (R2 < 1.5)
Xref = float(np.median(X[cal]))                   # airmass of the pixels used for the K-Cor calibration
sect = {}
for k, (a, b) in SECT.items():
    m = ok & insect(a, b) & (R2 >= 1.3)
    if m.sum() < 50: continue
    Cs = float(np.median(C[m])); Xs = float(np.median(X[m]))
    sect[k] = {"C_raw": Cs, "X_median": Xs, "h_offset_deg": float(np.median(h[m]) - H0),
               "C_corrected_to_Xref": float(np.median(C[m] * np.exp(tau * (X[m] - Xref)))), "n": int(m.sum())}
south = [sect[k]["C_raw"] for k in ("S coronal hole", "SE streamer", "SW") if k in sect]
north = [sect[k]["C_raw"] for k in ("N polar region", "NE", "NW streamer") if k in sect]
southc = [sect[k]["C_corrected_to_Xref"] for k in ("S coronal hole", "SE streamer", "SW") if k in sect]
northc = [sect[k]["C_corrected_to_Xref"] for k in ("N polar region", "NE", "NW streamer") if k in sect]
out = {"PA_zenith_solar_deg": PAZ, "h_sun_true_deg": H0, "X_sun_KY89": float(X_ky(H0)),
       "dX_dh_per_deg_at_sun": float((X_ky(H0 + 0.05) - X_ky(H0 - 0.05)) / 0.1),
       "fit_lnC_vs_X": {"tau": float(tau), "tau_bootstrap_16_84": [float(np.percentile(taus, 16)), float(np.percentile(taus, 84))],
                        "lnC0_at_X0": float(coef[0]), "rms_before": float(lnC.std()), "rms_after": float(res.std()), "n_bins": int(len(rows))},
       "free_cosine_fit": {"phase_deg": phase_best, "amplitude_lnC_per_Rsun": amp_per_r,
                           "tau_equivalent": amp_per_r / (RS_DEG * abs((X_ky(H0 + 0.05) - X_ky(H0 - 0.05)) / 0.1))},
       "X_ref_calibration_pixels": Xref, "sectors": sect,
       "north_over_south_C_raw": float(np.mean(north) / np.mean(south)) if north and south else None,
       "north_over_south_C_corrected": float(np.mean(northc) / np.mean(southc)) if northc and southc else None,
       "C_median_all_corrected_to_Xref": float(np.median((C * np.exp(tau * (X - Xref)))[cal])),
       "notes": "C in L/ms per 1e-9 B_sun. Positive tau means C grows towards the zenith (less extinction)."}
json.dump(out, open("diffext.json", "w"), indent=1)
print(json.dumps(out, indent=1))
