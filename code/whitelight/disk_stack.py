"""Stack the 19:52:51 CEST partial-phase video (2026-08-12-1752_8, 1 ms, gain 254, through the Solarix filter)
with the same linearisation and Bayer luminance as for the totality videos:
  Z (16-bit SER value) -> L = 65535 (Z/65535)^(1/0.6);  luminance = raw mosaic convolved with [1 2 1;2 4 2;1 2 1]/16.
Outputs (folder disk/):
  disk_frames.json  per-frame total crescent flux (aperture sum minus background), max raw values per Bayer channel
  disk_stack.npy    registered mean luminance stack (float32, L per frame = per 1 ms)
"""
import numpy as np, json, os, sys
from scipy import ndimage
VID = sys.argv[1] if len(sys.argv) > 1 else "1752_8"
SER_PATH = ("DATA/raw/captures/Jup/120826/"
            f"2026-08-12-{VID}-U-G-Jup.ser")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disk" if VID == "1752_8" else f"disk_{VID}"); os.makedirs(OUT, exist_ok=True)
P = 0.6
LUT = (65535.0 * (np.arange(65536) / 65535.0) ** (1.0 / P)).astype(np.float32)
K = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16

with open(SER_PATH, "rb") as f:
    hdr = f.read(178)
    fid = hdr[:14].decode(errors="replace")
    color, le, W, H, depth, N = np.frombuffer(hdr[18:42], "<i4")
    print("header", fid, "color", color, "LE flag", le, W, H, depth, N, flush=True)
    fsize = W * H * 2
    frames = []
    for i in range(N):
        b = f.read(fsize)
        if len(b) < fsize:
            break
        frames.append(i)
        a_le = np.frombuffer(b, "<u2").reshape(H, W)
        if i == 0:
            a_be = np.frombuffer(b, ">u2").reshape(H, W)
            # the correct byte order gives a smooth image: compare the median absolute neighbour difference
            d_le = np.median(np.abs(np.diff(a_le[::8, ::8].astype(float), axis=1)))
            d_be = np.median(np.abs(np.diff(a_be[::8, ::8].astype(float), axis=1)))
            order = "<u2" if d_le <= d_be else ">u2"
            print("byte order", order, "neighbour diffs LE/BE", d_le, d_be, flush=True)
            stack = np.zeros((H, W), np.float64); nst = 0; ref = None; rows = []
        Z = np.frombuffer(b, order).reshape(H, W)
        # maxima of the raw values per Bayer channel (RGGB): saturation check
        mx = {"R": int(Z[0::2, 0::2].max()), "G1": int(Z[0::2, 1::2].max()), "G2": int(Z[1::2, 0::2].max()), "B": int(Z[1::2, 1::2].max())}
        Lin = LUT[Z]
        Y = ndimage.convolve(Lin, K, mode="reflect")
        # background: median of the outer 150-pixel frame border
        border = np.concatenate([Y[:150].ravel(), Y[-150:].ravel(), Y[:, :150].ravel(), Y[:, -150:].ravel()])
        bg = float(np.median(border)); bgs = float(1.4826 * np.median(np.abs(border - bg)))
        Yb = Y - bg
        # crescent mask: above 5 % of the 99.9th percentile, dilated by 40 px to include seeing and scattered light
        thr = 0.05 * np.percentile(Yb, 99.9)
        m = ndimage.binary_dilation(Yb > thr, iterations=40)
        flux = float(Yb[m].sum()); npix = int(m.sum())
        cy, cx = ndimage.center_of_mass(np.where(Yb > thr, Yb, 0))
        if ref is None:
            ref = (cy, cx)
        sh = (ref[0] - cy, ref[1] - cx)
        stack += ndimage.shift(Yb, sh, order=1, mode="constant", cval=0.0); nst += 1
        rows.append({"frame": i, "bg": bg, "bg_sigma": bgs, "flux_L": flux, "npix_aperture": npix,
                     "centroid": [cy, cx], "max_raw": mx, "peak_L": float(np.percentile(Yb, 99.99))})
        print(i, f"bg {bg:.1f} flux {flux:.4e} peakL {rows[-1]['peak_L']:.0f} maxraw {mx}", flush=True)
np.save(os.path.join(OUT, "disk_stack.npy"), (stack / nst).astype(np.float32))
json.dump({"ser": SER_PATH, "header": {"color_id": int(color), "le_flag": int(le), "W": int(W), "H": int(H),
           "depth": int(depth), "N": int(N)}, "byte_order": order, "frames": rows}, open(os.path.join(OUT, "disk_frames.json"), "w"), indent=1)
print("done", nst, "frames", flush=True)
