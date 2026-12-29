"""Geometry of the 19:52:52 CEST crescent (disk_stack.npy): solar and lunar limb circles, background map, quick look.
Writes disk/disk_geom.json and disk/disk_quicklook.png."""
import numpy as np, json, os
from scipy import ndimage, optimize
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1] if len(sys.argv) > 1 else "disk")
Y = np.load(os.path.join(D, "disk_stack.npy")).astype(np.float64)   # background-subtracted (border median) mean, L per 1 ms
fr = json.load(open(os.path.join(D, "disk_frames.json")))
bg0 = float(np.median([r["bg"] for r in fr["frames"]]))
H, W = Y.shape
peak = np.percentile(Y, 99.99)
mask = Y > 0.3 * peak
cy, cx = ndimage.center_of_mass(mask)
# edge points: strongest gradient along rays from the crescent centroid
G = np.hypot(ndimage.sobel(ndimage.gaussian_filter(Y, 2), 0), ndimage.sobel(ndimage.gaussian_filter(Y, 2), 1))
pts = []
for ang in np.linspace(0, 2 * np.pi, 1440, endpoint=False):
    rr = np.arange(5, 1600, 0.5)
    yy = cy + rr * np.sin(ang); xx = cx + rr * np.cos(ang)
    ok = (yy > 2) & (yy < H - 3) & (xx > 2) & (xx < W - 3)
    if ok.sum() < 20: continue
    g = ndimage.map_coordinates(G, [yy[ok], xx[ok]], order=1)
    v = ndimage.map_coordinates(Y, [yy[ok], xx[ok]], order=1)
    # all crossings of half the local maximum brightness along the ray
    lv = v > 0.5 * peak * 0.5
    edges = np.where(np.diff(lv.astype(int)) != 0)[0]
    for e in edges:
        j = e + int(np.argmax(g[max(e - 6, 0):e + 7])) - min(e, 6)
        pts.append((yy[ok][j], xx[ok][j], ang))
pts = np.array(pts)
def fit_circle(y, x):
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]; b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None); x0, y0 = c[0], c[1]; r = np.sqrt(c[2] + x0 ** 2 + y0 ** 2)
    return x0, y0, r
# classify edge points: the solar limb is convex (brightness inside towards the centre of curvature),
# the lunar limb concave. Iterative robust fit: first circle = largest consistent set
def robust(points, nit=8, k=2.5):
    y, x = points[:, 0], points[:, 1]; sel = np.ones(len(x), bool)
    for _ in range(nit):
        x0, y0, r = fit_circle(y[sel], x[sel]); res = np.hypot(x - x0, y - y0) - r
        s = 1.4826 * np.median(np.abs(res[sel])); sel = np.abs(res) < max(k * s, 1.5)
    return (x0, y0, r), sel, res
# separate the two limbs: sample brightness just inside/outside each point along the direction to the crescent centroid
(sx, sy, sr), ssel, _ = robust(pts)
rest = pts[~ssel]
(mx, my, mr), msel, _ = robust(rest) if len(rest) > 50 else ((np.nan,) * 3, None, None)
geom = {"sun": {"x": sx, "y": sy, "r": sr, "n": int(ssel.sum())}, "moon": {"x": mx, "y": my, "r": mr, "n": int(msel.sum()) if msel is not None else 0},
        "border_background_L": bg0, "peak_L": float(peak)}
# the Sun is the circle with the most limb points; the Moon radius is fixed to the ephemeris ratio and only its
# centre is fitted on the remaining edge points that lie inside the solar circle
if geom["moon"]["n"] > geom["sun"]["n"]:
    geom["sun"], geom["moon"] = geom["moon"], geom["sun"]
S = geom["sun"]
RATIO = float(os.environ.get("MOON_SUN_RATIO", "1.0353"))     # DE440 topocentric: 980.5/947.1 at 17:52:52, 981.2/947.1 at 17:41:18
rm_fix = RATIO * S["r"]
cand = pts[np.hypot(pts[:, 1] - S["x"], pts[:, 0] - S["y"]) < S["r"] - 8]
def resm(p): return np.hypot(cand[:, 1] - p[0], cand[:, 0] - p[1]) - rm_fix
from scipy import optimize as _opt
m0 = [geom["moon"]["x"], geom["moon"]["y"]] if np.isfinite(geom["moon"]["x"]) else [S["x"], S["y"] + S["r"]]
solm = _opt.least_squares(resm, m0, loss="soft_l1", f_scale=2.0)
geom["moon_free_fit"] = dict(geom["moon"])
geom["moon"] = {"x": float(solm.x[0]), "y": float(solm.x[1]), "r": rm_fix, "n": int(len(cand)), "radius_fixed_ratio": RATIO,
                "rms_px": float(np.sqrt(np.median(solm.fun ** 2)))}
M = geom["moon"]
S["r_arcsec_if_1.262"] = S["r"] * 1.262; M["r_arcsec_if_1.262"] = M["r"] * 1.262
geom["moon_over_sun_radius"] = M["r"] / S["r"]
geom["centre_distance_over_Rsun"] = float(np.hypot(M["x"] - S["x"], M["y"] - S["y"]) / S["r"])
geom["plate_scale_from_sun_arcsec_per_px"] = 947.1 / S["r"]
print(json.dumps(geom, indent=1))
json.dump(geom, open(os.path.join(D, "disk_geom.json"), "w"), indent=1)
# quick look + radial profile of the background around the Sun centre (outside the Sun) and on the Moon
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].imshow(np.arcsinh(Y[::4, ::4] / 50), origin="lower", cmap="gray")
t = np.linspace(0, 2 * np.pi, 400)
for c, col in ((S, "y"), (M, "c")):
    ax[0].plot((c["x"] + c["r"] * np.cos(t)) / 4, (c["y"] + c["r"] * np.sin(t)) / 4, col + "--", lw=0.7)
ax[0].set_title("stack (asinh), sun yellow, moon cyan")
YY, XX = np.mgrid[0:H, 0:W]
rs = np.hypot(XX - S["x"], YY - S["y"]) / S["r"]; rm = np.hypot(XX - M["x"], YY - M["y"]) / M["r"]
bins = np.arange(0.0, 2.6, 0.02)
out = (rs > 1.0)
prof = [np.nanmedian(Y[out & (rs >= a) & (rs < a + 0.02)]) if (out & (rs >= a) & (rs < a + 0.02)).sum() > 200 else np.nan for a in bins]
onmoon = (rm < 0.98) & (rs < 1.0)
pm = [np.nanmedian(Y[onmoon & (rs >= a) & (rs < a + 0.02)]) if (onmoon & (rs >= a) & (rs < a + 0.02)).sum() > 200 else np.nan for a in bins]
ax[1].plot(bins + 0.01, np.array(prof) + bg0, label="outside the Sun (incl. border level)")
ax[1].plot(bins + 0.01, np.array(pm) + bg0, label="on the Moon, inside the solar disk")
ax[1].axhline(bg0, color="k", ls=":", label="border median"); ax[1].set_yscale("log"); ax[1].set_xlabel("r / R_sun"); ax[1].legend(fontsize=7)
# brightness across the crescent vs mu
mu = np.sqrt(np.clip(1 - rs ** 2, 0, 1))
vis = (rs < 1) & (rm > 1)
hb = ax[2].hexbin(mu[vis][::20], Y[vis][::20], gridsize=80, bins="log", cmap="Greys")
ax[2].set_xlabel("mu"); ax[2].set_ylabel("L per ms (border-subtracted)")
plt.tight_layout(); plt.savefig(os.path.join(D, "disk_quicklook.png"), dpi=90)
json.dump({"bins": list(bins + 0.01), "outside": [None if not np.isfinite(v) else float(v) for v in prof],
           "on_moon": [None if not np.isfinite(v) else float(v) for v in pm]}, open(os.path.join(D, "disk_bgprofile.json"), "w"))
print("onmoon pixels", int(onmoon.sum()), "visible pixels", int(vis.sum()))
