"""Appendix figure: photometric calibration on the solar disk and atmospheric extinction.
(a) 17:52:52 UT crescent (stack of 56 frames, 1 ms, Solarix film) with the fitted solar and lunar limbs
(b) direct-light brightness versus mu at 17:41 and 17:52 UT with the fitted quadratic limb-darkening law
(c) ln C1 (count rate per pixel for B_sun, gain-249 and totality-plate-scale equivalent, through the film) versus airmass:
    two disk epochs, and the K-Cor calibration at totality converted through the measured film transmittance
(d) K-Cor calibration constant versus position angle at 1.3-1.7 Rsun before and after the correction
Numbers: disk/disk_calib.json, disk_1741_2/disk_calib.json, diffext*.json, polar_extcorr.npy. Output figs/fig_extinction.pdf/png and extinction_numbers.json
"""
import numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import figstyle as FS
FS.setup()
def X_ky(h): return 1.0 / (np.sin(np.radians(h)) + 0.50572 * (h + 6.07995) ** -1.6364)
def app(h, P=963.0, T=30.0):  # apparent altitude (Saemundsson refraction, scaled to site pressure and temperature)
    R = 1.02 / np.tan(np.radians(h + 10.3 / (h + 5.11))) / 60.0 * (P / 1010.0) * (283.0 / (273.0 + T))
    return h + R
c52 = json.load(open("disk/disk_calib.json")); c41 = json.load(open("disk_1741_2/disk_calib.json"))
g52 = json.load(open("disk/disk_geom.json"))
zen = json.load(open("zenith_pa.json"))
h41, h52, htot = zen["1941"]["alt"], zen["1952"]["alt"], zen["totality"]["alt"]
X41, X52, Xtot = X_ky(app(h41)), X_ky(app(h52)), X_ky(app(htot))
GAIN = 10 ** (5 / 200.0)                 # gain 254 vs 249 (0.1 dB units)
SC = (1.262 / 1.2280) ** 2               # pixel solid angle totality / 17:52 (plate scales from the lunar and solar limbs)
T_FILM, T_ERR = 7.0e-7, 0.25            # Solarix A4, DIN CERTCO test report 0176-PZA-25 (luminous transmittance), +-25 %
C_K = 3.46e9                             # K-Cor calibration, L/ms per B_sun, region PA 150-210 (calibration_corrF.json)
de = json.load(open("diffext.json"))
# airmass of the K-Cor calibration region at totality, apparent altitude: shift the Sun-centre value by the region offset
Xref = Xtot + (de["X_ref_calibration_pixels"] - de["X_sun_KY89"])
# disk-equivalent of the K-Cor constant: what the 17:52 setup (film, gain 254, 17:52 plate scale) would record above that airmass
C1_K = C_K * T_FILM * GAIN / SC
lnC = np.log([c41["C1_L_per_ms_per_Bsun_1952"], c52["C1_L_per_ms_per_Bsun_1952"]]); Xd = np.array([X41, X52])
tau_disk = -(lnC[1] - lnC[0]) / (Xd[1] - Xd[0])
# halo-model systematic: variant fitted on the Moon only
lnCv = np.log([c41["variant_halo_fit_on_moon_only"]["C1"], c52["variant_halo_fit_on_moon_only"]["C1"]])
tau_disk_v = -(lnCv[1] - lnCv[0]) / (Xd[1] - Xd[0])
# three-point fit (weights: disk points 3 %, K-Cor point 0.29 in ln = film 25 % + K-Cor 15 %)
xs = np.r_[Xd, Xref]; ys = np.r_[lnC, np.log(C1_K)]; sig = np.r_[0.03, 0.03, np.hypot(np.log(1 + T_ERR), np.log(1.15))]
A = np.c_[np.ones(3), xs] / sig[:, None]; co, *_ = np.linalg.lstsq(A, ys / sig, rcond=None); tau3 = -co[1]
cov = np.linalg.inv(A.T @ A); tau3_err = float(np.sqrt(cov[1, 1]))
# predicted totality calibration from the disk alone (tau from AERONET 0.32 and from the disk pair)
pred = {f"tau={t:.2f}": float(np.exp(lnC[1] - t * (Xref - X52)) / (T_FILM * GAIN / SC) / 1e9) for t in (tau_disk, 0.32)}
out = {"airmass_apparent": {"17:41": X41, "17:52": X52, "totality_sun": Xtot, "Kcor_region": Xref},
       "C1": {"17:41": float(np.exp(lnC[0])), "17:52": float(np.exp(lnC[1]))}, "tau_disk_pair": tau_disk, "tau_disk_pair_moon_only_halo": tau_disk_v,
       "C1_equivalent_of_Kcor": C1_K, "tau_three_point": tau3, "tau_three_point_err": tau3_err,
       "predicted_C_totality_per_1e-9Bsun": pred, "C_Kcor_per_1e-9Bsun": C_K / 1e9,
       "factors": {"gain": GAIN, "solid_angle": SC, "film_T": T_FILM}}
json.dump(out, open("extinction_numbers.json", "w"), indent=1); print(json.dumps(out, indent=1))

fig, ax = plt.subplots(1, 4, figsize=(FS.COL2, FS.COL2 * 0.26), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
# (a)
Y = np.load("disk/disk_stack.npy")[::4, ::4]; S, M = g52["sun"], g52["moon"]
h_, w_ = Y.shape; ext = [(-S["x"]) / S["r"], (w_ * 4 - S["x"]) / S["r"], (-S["y"]) / S["r"], (h_ * 4 - S["y"]) / S["r"]]
a = ax[0]; a.set_facecolor("k"); a.imshow(np.arcsinh(np.clip(Y, 0, None) / 300.0), origin="lower", extent=ext, cmap="gray")
t = np.linspace(0, 2 * np.pi, 400)
a.plot(np.cos(t), np.sin(t), color="#ffcc00", lw=0.7)
a.plot((M["x"] - S["x"]) / S["r"] + M["r"] / S["r"] * np.cos(t), (M["y"] - S["y"]) / S["r"] + M["r"] / S["r"] * np.sin(t), color="#40c0ff", lw=0.7)
a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.45); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
a.text(0.04, 0.04, "(a)", transform=a.transAxes, color="w", va="bottom", fontsize=7)
a.text(0.0, -1.2, "solar limb", color="#ffcc00", fontsize=6.5, ha="center", va="bottom"); a.text(0.0, 1.38, "lunar limb", color="#40c0ff", fontsize=6.5, ha="center", va="top")
# (b)
b = ax[1]
for c, col, lab in ((c41, "tab:blue", "19:41"), (c52, "tab:orange", "19:52")):
    ld = c["limb_darkening_binned"]; mu = np.array([q["mu"] for q in ld]); I = np.array([q["I_over_mean"] for q in ld])
    b.plot(mu, I, "o", ms=2.5, color=col)
    u, v = c["limb_darkening_quadratic"]["u"], c["limb_darkening_quadratic"]["v"]; mm = np.linspace(0, 1, 50)
    b.plot(mm, (1 - u * (1 - mm) - v * (1 - mm) ** 2) / (1 - u / 3 - v / 6), color=col, lw=0.8)
    b.text(0.97, 0.35 if lab == "19:41" else 0.22, f"{lab} CEST", transform=b.transAxes, color=col, ha="right", fontsize=6.5)
b.set_xlabel(r"$\mu=\cos\theta$"); b.set_ylabel(r"$I(\mu)/\langle I\rangle$"); b.set_xlim(0, 1.02)
b.text(0.04, 0.96, "(b)", transform=b.transAxes, va="top", fontsize=7)
# (c)
c_ = ax[2]; xx = np.linspace(3.2, 8.6, 50)
c_.plot(xx, lnC[1] - tau_disk * (xx - X52), color="tab:orange", lw=0.8)
c_.plot(xx, lnC[1] - 0.32 * (xx - X52), color="0.4", lw=0.8, ls="--")
c_.plot(Xd, lnC, "o", ms=3.5, color="tab:orange"); c_.errorbar([Xref], [np.log(C1_K)], yerr=[sig[2]], fmt="s", ms=3.5, color="k", capsize=2, lw=0.8)
c_.text(X41 + 0.45, lnC[0] + 0.06, "solar disk", color="tab:orange", fontsize=6.5, va="top", ha="left")
c_.text(Xref - 0.35, np.log(C1_K) - 0.05, "K-Cor,\ntotality", color="k", fontsize=6.5, ha="right", va="center")
c_.text(5.6, lnC[1] - tau_disk * (5.6 - X52) + 0.08, rf"$\tau={tau_disk:.2f}$", color="tab:orange", fontsize=6.5, va="bottom")
c_.text(3.15, 8.45, "$\\tau=0.32$\n(AERONET)", color="0.35", fontsize=6.5, va="top", ha="left")
c_.set_xlabel("airmass"); c_.set_ylabel(r"$\ln C_1$ (counts ms$^{-1}$ per $B_\odot$)")
c_.text(0.96, 0.96, "(c)", transform=c_.transAxes, va="top", ha="right", fontsize=7)
# (d)
d = ax[3]
PA = np.load("polar_pa.npy"); RR = np.load("polar_r.npy")
exec(open("diffext.py").read().split("# bin medians")[0].split("import thomson as T")[1].replace("PA = np.load(\"polar_pa.npy\"); RR = np.load(\"polar_r.npy\")", ""), globals()) if False else None
import thomson as T
Pp = np.load("polar_hdr6.npy"); Pbg = np.load("polar_bg.npy"); Kp = np.load("polar_kcor_pb.npy"); corr = np.load("polar_extcorr.npy")
rg = np.linspace(1.0, 4, 200); pp, tt = T.los(T.ne_BA, rg); p_of_r = np.interp(RR, rg, pp / tt)
F = 1e-6 * 0.0532 / 0.77 * RR ** -2.5; P2, R2 = np.meshgrid(PA, RR)
C = (Pp - Pbg) / ((Kp / p_of_r[:, None] + F[:, None]) * 1e9)
ok = np.isfinite(C) & (Kp > 2e-8) & (Pp - Pbg > 0) & (R2 >= 1.3) & (R2 <= 1.7)
for arr, col, lab, dy in ((C, "0.6", "as observed", 0.0), (C * corr, "k", "corrected", 0.0)):
    pa_b, med = [], []
    for a0 in np.arange(0, 360, 6):
        m = ok & (P2 >= a0) & (P2 < a0 + 6)
        if m.sum() > 100: pa_b.append(a0 + 3); med.append(np.median(arr[m]))
    d.plot(pa_b, med, "o-", ms=2, lw=0.7, color=col)
    pass
d.axvline(zen["totality"]["PA_zenith_solar"], color="#d08000", lw=0.7, ls=":"); d.text(zen["totality"]["PA_zenith_solar"] + 5, 1.75, "zenith", color="#d08000", fontsize=6.5)
d.text(190, 6.7, "as observed", color="0.55", fontsize=6.5, ha="center"); d.text(190, 6.0, "corrected", color="k", fontsize=6.5, ha="center")
d.set_xlabel("position angle (deg)"); d.set_ylabel(r"$C$ (counts ms$^{-1}$ per $10^{-9}B_\odot$)", fontsize=6.3); d.set_xlim(0, 360); d.set_xticks([0, 90, 180, 270, 360]); d.set_ylim(1.5, 8)
d.text(0.04, 0.96, "(d)", transform=d.transAxes, va="top", ha="left", fontsize=7)
plt.tight_layout(w_pad=0.6); FS.save(fig, "fig_extinction"); print("saved")
