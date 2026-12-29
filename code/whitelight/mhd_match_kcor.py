"""Three-way structure comparison: eclipse K (corrected), K-Cor (pB/p_BA), PSI MHD tB, on common position angles per band.
NCC of 60-deg-detrended log profiles at zero lag. Separates problems of our image from problems of the model.
Also the mean model/K-Cor brightness ratio by sector (independent of our image). Output mhd_match_kcor.json"""
import numpy as np, json
exec(open("mhd_match.py").read().split("BANDS = ")[0])
import thomson as T
Kp = np.load("polar_kcor_pb.npy"); rg = np.linspace(1.0, 4, 200); pp, tt = T.los(T.ne_BA, rg); p_of_r = np.interp(RR, rg, pp / tt)
KC = Kp / p_of_r[:, None]
out = {}
for (r0, r1) in ((1.15, 1.3), (1.3, 1.45), (1.45, 1.6), (1.6, 1.75), (1.75, 1.9)):
    s = (RR >= r0) & (RR < r1)
    E = Kmap(True)[s]; Mb = M[s]; Kc = KC[s]
    v = np.isfinite(E) & (E > 0) & np.isfinite(Mb) & np.isfinite(Kc) & (Kp[s] > 2e-8)
    ok = v.mean(0) > 0.3
    prof = {n: np.nanmean(np.log(np.where(v, A, np.nan)), axis=0) for n, A in (("eclipse", E), ("kcor", Kc), ("mhd", Mb))}
    ok = ok & np.all([np.isfinite(p) for p in prof.values()], axis=0)
    h = {n: hp(p, ok) for n, p in prof.items()}
    def c(a, b): k = np.isfinite(h[a]) & np.isfinite(h[b]); return float(np.corrcoef(h[a][k], h[b][k])[0, 1]) if k.sum() > 40 else None
    out[f"{r0}-{r1}"] = {"coverage_deg": float(ok.sum() * DPA), "eclipse_vs_kcor": c("eclipse", "kcor"), "eclipse_vs_mhd": c("eclipse", "mhd"), "kcor_vs_mhd": c("kcor", "mhd")}
    print(f"{r0}-{r1}: cov {ok.sum()*DPA:4.0f} deg  eclipse-KCor {out[f'{r0}-{r1}']['eclipse_vs_kcor']}  eclipse-MHD {out[f'{r0}-{r1}']['eclipse_vs_mhd']}  KCor-MHD {out[f'{r0}-{r1}']['kcor_vs_mhd']}")
json.dump(out, open("mhd_match_kcor.json", "w"), indent=1)
