"""Test for an illumination gradient across the detector at 19:52: fit the direct-disk residual ratio with a plane in (x, y).
Uses the model of disk_calib.py (same downsampling, same halo, same law)."""
import numpy as np, json, os
exec(open("disk_calib.py").read().split("# variants for the systematic error")[0].replace("print(hist[-1], flush=True)", "pass"))
ratio = (Yd - Hh - s0) / disk_model(C1, u, v)
m = fit_disk
X = (xx[m] - S["x"]) / S["r"]; Yy = (yy[m] - S["y"]) / S["r"]
A_ = np.c_[np.ones(m.sum()), X, Yy]
coef, *_ = np.linalg.lstsq(A_, ratio[m], rcond=None)
res = ratio[m] - A_ @ coef
# also with mu-dependent term to absorb limb-darkening imperfections
A2 = np.c_[A_, mu[m], mu[m] ** 2]
coef2, *_ = np.linalg.lstsq(A2, ratio[m], rcond=None)
out = {"plane_fit": {"c0": coef[0], "dx_per_Rsun": coef[1], "dy_per_Rsun": coef[2]},
       "plane_fit_with_mu_terms": {"c0": coef2[0], "dx_per_Rsun": coef2[1], "dy_per_Rsun": coef2[2]},
       "rms_after_plane": float(res.std()), "disk_extent_px": [float(xx[m].min()), float(xx[m].max()), float(yy[m].min()), float(yy[m].max())],
       "change_across_2500px_x": float(coef[1] * 2500 / S["r"]), "change_across_2500px_y": float(coef[2] * 2500 / S["r"])}
print(json.dumps(out, indent=1)); json.dump(out, open("disk/disk_gradient.json", "w"), indent=1)
