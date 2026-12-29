"""North-south calibration ratio after (a) differential extinction with tau from our two-epoch Langley fit (0.27) and AERONET (0.32),
and (b) additionally the illumination gradient measured across the solar disk at 19:52 (minus its extinction part), assumed fixed
in the camera (alt-az) frame. Reuses the arrays of diffext.py. Output diffext2.json."""
import numpy as np, json
exec(open("diffext.py").read().split("# bin medians")[0])
g = json.load(open("disk/disk_gradient_orientation.json"))
zen52 = json.load(open("zenith_pa.json"))["1952"]
def X_ky(h): return 1.0 / (np.sin(np.radians(h)) + 0.50572 * (h + 6.07995) ** -1.6364)
dX52 = g["dX_per_Rsun_1952"]
tot_ln = np.log1p(g["gradient_per_Rsun"]); ang = np.radians(g["gradient_PA_solar"] - zen52["PA_zenith_solar"])
along_tot, perp_tot = tot_ln * np.cos(ang), tot_ln * np.sin(ang)       # per Rsun, in ln
SECTS = {"S coronal hole": (185, 215), "SE streamer": (146, 158), "SW": (225, 262), "W streamer": (255, 285),
         "NW streamer": (305, 335), "NE": (20, 45), "N polar region": (345, 15)}
def insect(a, b): return ((P2 >= a) & (P2 < b)) if a < b else ((P2 >= a) | (P2 < b))
# offsets of each pixel from the Sun centre, along the zenith and perpendicular to it (Rsun)
d_al = R2 * np.cos(np.radians(P2 - PAZ)); d_pe = R2 * np.sin(np.radians(P2 - PAZ))
cal = ok & (R2 < 1.5); Xref = float(np.median(X[cal]))
out = {"gradient_1952_ln_per_Rsun": {"along_zenith": along_tot, "perpendicular": perp_tot}}
for tau in (0.0, 0.27, 0.32, 0.79):
    for instr in (False, True):
        corr = np.exp(tau * (X - Xref))
        if instr:
            ia = along_tot - tau * dX52             # instrumental part along the vertical
            corr = corr * np.exp(-(ia * d_al + perp_tot * d_pe))
        Cc = C * corr
        sect = {}
        for k, (a, b) in SECTS.items():
            m = ok & insect(a, b) & (R2 >= 1.3)
            sect[k] = float(np.median(Cc[m]))
        S_ = np.mean([sect[k] for k in ("S coronal hole", "SE streamer", "SW")]); N_ = np.mean([sect[k] for k in ("N polar region", "NE", "NW streamer")])
        # residual scatter of ln C over bins after correction
        lnc = []
        for a in np.arange(0, 360, 4):
            for r0 in np.arange(1.15, 1.70, 0.05):
                m = ok & (P2 >= a) & (P2 < a + 4) & (R2 >= r0) & (R2 < r0 + 0.05)
                if m.sum() >= 20: lnc.append(np.log(np.median(Cc[m])))
        out[f"tau={tau}|instrumental_gradient={instr}"] = {"sector_C": sect, "north_over_south": float(N_ / S_),
                                                           "rms_lnC_bins": float(np.std(lnc)), "C_cal_region_median": float(np.median(Cc[cal]))}
json.dump(out, open("diffext2.json", "w"), indent=1)
for k, v in out.items():
    if k.startswith("tau"): print(k, "N/S", round(v["north_over_south"], 3), "rms", round(v["rms_lnC_bins"], 3), "Ccal", round(v["C_cal_region_median"], 2))
print(out["gradient_1952_ln_per_Rsun"])
