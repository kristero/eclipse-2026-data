"""Redraw Figs. 1-3 and the spectra, GNSS and VLF figures of the paper from the data in this repository.

Usage:  python figures/make_figures.py        (writes PDF files to figures/output/)
Needs:  numpy, scipy, pandas, matplotlib, astropy
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from matplotlib.colors import LogNorm
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "output"
OUT.mkdir(exist_ok=True)
WL = ROOT / "whitelight"
COL1, COL2 = 88 / 25.4, 180 / 25.4      # A&A column widths (inch)
C2, C3 = "20:28:26", "20:29:40"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "axes.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def hours(series):
    """'HH:MM:SS' -> decimal hours."""
    return np.array([int(a) + int(b) / 60 + int(c) / 3600 for a, b, c in (t.split(":") for t in series)])


def xy(pa, r):
    """Position angle (deg, from solar north through east) and distance -> plot coordinates with east to the left."""
    return -r * np.sin(np.radians(pa)), r * np.cos(np.radians(pa))


# ---------------------------------------------------------------- Fig. 1
def corona():
    hdu = fits.open(WL / "corona_brightness.fits.fz")[1]
    B, h = hdu.data, hdu.header
    S = fits.getdata(WL / "structure_map.fits.fz")
    ny, nx = B.shape
    cx, cy, rs = h["CRPIX1"] - 1, h["CRPIX2"] - 1, h["R_SUN"]
    ext = [(-cx - .5) / rs, (nx - cx - .5) / rs, (-cy - .5) / rs, (ny - cy - .5) / rs]
    fig = plt.figure(figsize=(COL2, COL2 * .60))
    gs = fig.add_gridspec(2, 2, height_ratios=[.028, 1], hspace=.03, wspace=.04)
    ax, cax = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])], fig.add_subplot(gs[0, 0])
    im = ax[0].imshow(np.where(B > 0, B, np.nan), origin="lower", extent=ext, cmap="inferno",
                      norm=LogNorm(2e-9, 2.5e-7))
    fig.colorbar(im, cax=cax, orientation="horizontal", label=r"$B$ (K+F corona) [$B_\odot$]")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    logB = np.log10(np.where(B[::4, ::4] > 0, B[::4, ::4], np.nan))
    ok = np.isfinite(logB)
    smooth = ndimage.gaussian_filter(np.nan_to_num(logB), 3) / np.maximum(ndimage.gaussian_filter(ok * 1., 3), 1e-6)
    smooth[~ok] = np.nan
    yy, xx = np.mgrid[0:ny:4, 0:nx:4]
    cs = ax[0].contour((xx - cx) / rs, (yy - cy) / rs, smooth, levels=[-8, -7.5, -7, -6.8], colors="w", linewidths=.4)
    ax[0].clabel(cs, fmt=lambda v: f"{v:.1f}", fontsize=6)
    v1, v2 = np.nanpercentile(S, [1.5, 99.5])
    ax[1].imshow(S, origin="lower", extent=ext, cmap="gray", vmin=v1, vmax=v2)
    ray = pd.read_csv(WL / "north_east_ray.csv")
    ax[1].plot(*xy(ray.position_angle_deg, ray.r_rsun), color="#ffcc00", lw=.6, ls=":")
    fan = json.load(open(WL / "plume_fan_fit.json"))["power_law_fan"]
    r = np.linspace(1.16, 1.68, 60)
    for d in np.arange(-24, 31, 6):
        ax[1].plot(*xy(fan["axis_pa_deg"] + d * (r / 1.16) ** fan["k"], r), color="#ff7f50", lw=.8, ls=(0, (2, 1.2)))
    for a in ax:
        a.set_facecolor("0.35")
        a.add_patch(plt.Circle((0, 0), 1, color="k", zorder=3))
        a.set(xlim=(-2.75, 2.75), ylim=(-2.2, 3.45), aspect="equal", xlabel=r"$x$ ($R_\odot$, west $\rightarrow$)")
    ax[0].set_ylabel(r"$y$ ($R_\odot$, solar north $\uparrow$)")
    ax[1].set_yticklabels([])
    save(fig, "corona_composite")


# ---------------------------------------------------------------- Fig. 2
def density():
    s = pd.read_csv(WL / "density_temperature_by_sector.csv")
    p = pd.read_csv(WL / "density_temperature_by_position_angle.csv")
    p["x"] = (p.position_angle_deg + 90) % 360 - 90          # keeps the north pole continuous
    p = p.sort_values("x")
    fig, ax = plt.subplots(1, 3, figsize=(COL2, COL2 * .33), gridspec_kw=dict(wspace=.42, width_ratios=[1, 1.35, 1.35]))
    for name, g in s.groupby("sector", sort=False):
        line, = ax[0].semilogy(g.r_rsun, g.ne_cm3, lw=1.2, label=name)
        ax[0].fill_between(g.r_rsun, g.ne_min_cm3, g.ne_max_cm3, color=line.get_color(), alpha=.25, lw=0)
        ax[0].semilogy(g.r_rsun, g.ne_mhd_cm3, ":", color=line.get_color(), lw=.8)
    ax[0].set(xlim=(1.1, 3), ylim=(1e5, 3e8), xlabel=r"$r$ ($R_\odot$)", ylabel=r"$n_e$ (cm$^{-3}$)")
    ax[0].legend(fontsize=4.2)
    for r, c in (("1.5", "k"), ("2.0", "tab:red")):
        ax[1].semilogy(p.x, p[f"ne_{r}_cm3"], "o", ms=1.6, color=c, label=rf"eclipse {r} $R_\odot$")
        ax[1].semilogy(p.x, p[f"ne_mhd_{r}_cm3"], color=c, lw=.7, label=rf"MHD {r} $R_\odot$")
        ax[2].plot(p.x, p[f"T_mhd_{r}_MK"], color=c, lw=.7, label=rf"MHD {r} $R_\odot$")
    ax[1].set(ylim=(1e5, 1e8), ylabel=r"$n_e$ (cm$^{-3}$)")
    lo, hi = (ndimage.median_filter(p[k].to_numpy(), 5) for k in ("T_mid_min_MK", "T_mid_max_MK"))
    ax[2].fill_between(p.x, lo, hi, color=".75", alpha=.6, lw=0)
    sc = ax[2].scatter(p.x, p.T_mid_MK, c=p.r_mid_rsun, s=3, cmap="viridis", vmin=1.3, vmax=2.2, zorder=3)
    fig.colorbar(sc, ax=ax[2], label=r"fit mid-radius ($R_\odot$)")
    ax[2].set(ylim=(.4, 2.1), ylabel=r"scale-height temperature $T_H$ (MK)")
    for a in ax[1:]:
        a.set(xlim=(-90, 270), xticks=[-90, 0, 90, 180, 270], xlabel="position angle (deg)")
        a.set_xticklabels(["270", "0", "90", "180", "270"])
        a.legend(fontsize=5, loc="lower center", ncol=2, bbox_to_anchor=(.5, 1))
    save(fig, "density_temperature")


# ---------------------------------------------------------------- Fig. 3
def geometry():
    f = fits.open(WL / "tilt_maps.fits.fz")
    h = f["ECLIPSE"].header
    ny, nx = f["ECLIPSE"].data.shape
    pa = h["CRVAL1"] + h["CDELT1"] * np.arange(nx)
    r = h["CRVAL2"] + h["CDELT2"] * np.arange(ny)
    fig = plt.figure(figsize=(COL2, COL2 * .70))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=.4, wspace=.14)
    cover = ndimage.gaussian_filter(1. - f["COVERAGE"].data, 3)
    ray = pd.read_csv(WL / "north_east_ray.csv")
    axes = []
    for i, (n, t) in enumerate((("ECLIPSE", "(a) eclipse"), ("MHD", "(b) MHD"), ("PFSS_GONG", "(c) PFSS, GONG, 2.5"),
                                ("PFSS_ADAPT", "(d) PFSS, ADAPT, 3.0"))):
        a = fig.add_subplot(gs[0, i])
        im = a.imshow(f[n].data, origin="lower", aspect="auto", extent=[pa[0], pa[-1], r[0], r[-1]], cmap="RdBu_r",
                      vmin=-30, vmax=30, interpolation="nearest")
        a.contour(pa, r, cover, levels=[.5], colors="k", linewidths=.4)
        a.invert_xaxis()
        a.set_title(t, fontsize=6.3)
        a.set(xticks=[60, 30, 0, -30, -60], xlabel="PA (deg)")
        a.set_xticklabels(["60", "30", "0", "330", "300"])
        if i:
            a.set_yticklabels([])
        else:
            a.plot(ray.position_angle_deg, ray.r_rsun, color="gold", lw=.8, ls="--")
            a.set_ylabel(r"$r$ ($R_\odot$)")
        axes.append(a)
    fig.colorbar(im, ax=axes, label="tilt from radial (deg)", fraction=.02, pad=.01)
    t = pd.read_csv(WL / "ray_tilts.csv")
    low = gs[1, :].subgridspec(1, 2, wspace=.28)
    a = fig.add_subplot(low[0])
    for sec, m in (("NE", "o"), ("N", "s")):
        g = t[(t.sector == sec) & (t.smoothing_scale == "medium")]
        a.plot(g.r_rsun, g.tilt_eclipse_deg, m, color="k", ms=3, label=f"eclipse {sec}")
        a.plot(g.r_rsun, g.tilt_mhd_deg, m + "-", color="tab:green", ms=2.5, lw=.8, label=f"MHD {sec}")
        if sec == "NE":
            for k, c, lab in (("gong_2.5", "tab:orange", "PFSS GONG 2.5"), ("gong_3.5", "tab:red", "PFSS GONG 3.5"),
                              ("adapt0_2.5", "tab:cyan", "PFSS ADAPT 2.5"), ("adapt0_3.0", "tab:blue", "PFSS ADAPT 3.0")):
                a.plot(g.r_rsun, g[f"tilt_pfss_{k}_deg"], "o-", color=c, ms=2, lw=.6, label=lab)
    a.axhline(0, color=".5", lw=.5)
    a.set(xlabel=r"$r$ ($R_\odot$)", ylabel="mean tilt (deg)", ylim=(-24, 21), xlim=(1.98, 2.72))
    a.legend(fontsize=4.6, ncol=3, loc="upper center")
    b = fig.add_subplot(low[1])
    p = pd.read_csv(WL / "plume_tilts.csv")
    fit = json.load(open(WL / "plume_fan_fit.json"))
    b.errorbar(p.position_angle_deg, p.tilt_deg, p.tilt_err_deg, fmt="o", color="k", ms=2.5, lw=.6, label="plumes")
    x = np.linspace(148, 228, 200)
    q = fit["power_law_fan"]
    b.plot(x, np.degrees(np.arctan(q["k"] * np.radians(x - q["axis_pa_deg"]))), color="tab:red", lw=.9, label="fan")
    q = fit["virtual_focus"]
    d, dp = q["distance_from_sun_centre_rsun"], np.radians(x - q["axis_pa_deg"])
    b.plot(x, np.degrees(np.arctan2(d * np.sin(dp), 1.46 - d * np.cos(dp))), "--", color="tab:blue", lw=.8, label="focus")
    b.plot(x, np.degrees(np.arctan(np.tan(np.radians(x - fit["dipole"]["axis_pa_deg"])) / 2)), ":", color=".3", lw=.9,
           label="dipole")
    b.set(xlabel="PA (deg)", ylabel="plume tilt from radial (deg)", xlim=(148, 228), ylim=(-45, 68))
    b.legend(loc="upper left")
    save(fig, "magnetic_geometry")


# ---------------------------------------------------------------- spectra
def spectra():
    d = pd.read_csv(ROOT / "spectra" / "partial_phase_spectra.csv")
    fig, a = plt.subplots(figsize=(COL2, COL2 * .36))
    for c in d.columns[1:]:
        t = c.split("_")[1]
        a.plot(d.wavelength_nm, (d[c] - 2000) / 1e3, lw=.7, label=f"{t[:2]}:{t[2:4]}:{t[4:]} CEST")
    a.set(xlim=(380, 895), ylim=(-1, 46), xlabel="wavelength (nm)", ylabel=r"counts $-$ 2000 ($10^3$)")
    a.legend()
    save(fig, "spectra_partial")


# ---------------------------------------------------------------- GNSS
def gnss():
    p = pd.read_csv(ROOT / "gnss" / "position.csv")
    q = pd.read_csv(ROOT / "gnss" / "quality_and_tec.csv")

    def roll(df, col, minutes):
        t = df.t_from_max_min.to_numpy()
        step = np.median(np.diff(t))
        v = df[col].rolling(max(1, int(round(minutes / step))), center=True, min_periods=1).median().to_numpy(float)
        v[np.r_[False, np.diff(t) > 3 * step]] = np.nan
        return v

    fig, ax = plt.subplots(2, 1, figsize=(COL1, COL1 * 1.15), sharex=True, gridspec_kw=dict(hspace=.08))
    for a in ax:
        a.axvspan(-55.32, 51.98, color="#fdf3dd", lw=0)
        a.axvspan(-.6, .63, color="#e9b44c", lw=0)
    for c, col in (("east_m", "#1f77b4"), ("north_m", "#d62728")):
        ax[0].plot(p.t_from_max_min, roll(p, c, 2.5), color=col, lw=.9, label=c[:-2])
    for c, col in (("reported_accuracy_m", "#c55a11"), ("empirical_horizontal_scatter_m", "#2a9d5c")):
        ax[1].plot(p.t_from_max_min, roll(p, c, 2.5), color=col, lw=.9, label=c[:-2].replace("_", " "))
    b = ax[1].twinx()
    b.plot(q.t_from_max_min, roll(q, "pdop", 3), "--", color="#6a51a3", lw=.9)
    b.set_ylabel("PDOP", color="#6a51a3")
    ax[0].set_ylabel("displacement (m)")
    ax[1].set(ylabel="position uncertainty (m)", xlabel="minutes from eclipse maximum (20:29:02 CEST)",
              xlim=(p.t_from_max_min.min(), p.t_from_max_min.max()))
    for a in ax:
        a.legend(loc="upper left")
    save(fig, "gnss_timeseries")


# ---------------------------------------------------------------- VLF radio
def radio():
    lev = pd.read_csv(ROOT / "radio" / "band_level.csv")
    amp = pd.read_csv(ROOT / "radio" / "amplitudes.csv")
    dly = pd.read_csv(ROOT / "radio" / "delays.csv")
    fig, ax = plt.subplots(3, 1, figsize=(COL1, COL1 * 1.5), sharex=True,
                           gridspec_kw=dict(hspace=.09, height_ratios=[.8, 1.35, 1.05]))
    for a in ax:
        a.axvspan(*hours(["19:33:43", "21:21:01"]), color="#fdf3dd", lw=0)
        a.axvspan(*hours([C2, C3]), color="#e9b44c", lw=0)
        a.axvline(hours(["21:11:00"])[0], color=".45", lw=.6, ls=":")
    t, y, n = hours(lev.time_cest), lev.level_db.to_numpy(), 10
    k = len(t) // n
    tt, yy = t[:k * n].reshape(k, n).mean(1), np.median(y[:k * n].reshape(k, n), 1)
    yy[np.r_[False, np.diff(tt) > .01]] = np.nan
    ax[0].plot(tt, yy, color=".25", lw=.8)
    ax[0].set(ylabel="level (dB)", ylim=(56.5, 65.5))
    t = hours(amp.time_cest)
    # times of the two level changes, a short disturbance, and the end of the useful recording
    skip = (abs(t - hours(["19:33:16"])[0]) < .006) | (t > hours(["22:07:00"])[0])
    for a, b in (("20:06:54", "20:08:42"), ("21:46:05", "21:48:35")):
        skip |= (t > hours([a])[0]) & (t < hours([b])[0])
    for c, col, lab in (("germany_23.4khz", "#1f77b4", "Germany, 23.4 kHz"), ("uk_22.1khz", "#d9480f", "UK, 22.1 kHz"),
                        ("usa_24.0khz", "#222222", "USA, 24.0 kHz")):
        v = amp[f"amplitude_{c}_db"].to_numpy(float).copy()
        v[skip] = np.nan
        w = [v[max(0, i - 4):i + 5] for i in range(len(v))]
        v = np.array([np.nanmedian(x) if np.isfinite(x).sum() > 4 else np.nan for x in w])
        v[np.r_[False, np.diff(t) > .02]] = np.nan
        ax[1].plot(t, v, color=col, lw=1.1, label=lab)
    ax[1].set(ylabel="amplitude (dB)", ylim=(-9.2, 4.4))
    t = hours(dly.time_cest)
    for c, col, lab in (("usa_minus_uk", "#222222", "USA minus UK"), ("germany_minus_uk", "#1f77b4", "Germany minus UK")):
        g = dly[f"delay_{c}_us"].notna()
        ax[2].fill_between(t[g], dly[f"delay_{c}_min_us"][g], dly[f"delay_{c}_max_us"][g], color=col, alpha=.18, lw=0)
        ax[2].plot(t[g], dly[f"delay_{c}_us"][g], color=col, lw=1.2, label=lab)
    ax[2].axhline(0, color=".6", lw=.5)
    ax[2].set(ylabel=r"extra delay ($\mu$s)", ylim=(-1.3, 2.9), xlabel="CEST on 12 August 2026",
              xlim=hours(["19:14:00", "22:08:00"]))
    ticks = np.arange(19.5, 22.1, .5)
    ax[2].set_xticks(ticks, [f"{int(x)}:{round(x % 1 * 60):02d}" for x in ticks])
    for a in ax[1:]:
        a.legend(fontsize=6)
    save(fig, "radio_timeseries")


if __name__ == "__main__":
    for make in (corona, density, geometry, spectra, gnss, radio):
        make()
