"""Apparent polarisation degree p_obs = pB(K-Cor) / K(eclipse) versus PA, relative to the plane-of-sky value for a radial
density model (van de Hulst). Low p_obs/p_pos flags brightness from out-of-plane material or unpolarised excess light."""
import numpy as np, json
import thomson as T, ne_atlas as NA, base as B
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); Pp=np.load("polar_hdr6.npy"); Pbg=np.load("polar_bg.npy"); Kp=np.load("polar_kcor_pb.npy")
Kecl=(Pp-Pbg)/B.C_CAL-NA.F_corona(RR[:,None],PA[None,:])
rho=np.array([1.35,1.45,1.55,1.65,1.75])
pB,tB=T.los(T.ne_BA,rho,u=0.58); ppos_BA=pB/tB
# p for a steeper (hole-like) profile, to show model dependence
pB2,tB2=T.los(lambda r:1e8*(1.55*r**-6+2.99*r**-16)*0.2,rho,u=0.58); ppos_st=pB2/tB2
print("p_POS (BA):",np.round(ppos_BA,3)," (steep):",np.round(ppos_st,3))
out={"rho":rho.tolist(),"p_pos_BA":ppos_BA.tolist(),"sectors":{}}
rows=[]
for p0 in range(0,360,10):
    sel=(PA>=p0)&(PA<p0+10); line=[]
    for i,r in enumerate(rho):
        s=(RR>=r-0.05)&(RR<r+0.05)
        k=Kp[np.ix_(s,sel)]; e=Kecl[np.ix_(s,sel)]; ok=np.isfinite(k)&np.isfinite(e)&(e>0)
        if ok.mean()<0.6: line.append(None); continue
        q=np.nanmedian(k[ok])/np.nanmedian(e[ok])/ppos_BA[i]; line.append(float(q))
    rows.append((p0+5,line))
    print(f"PA {p0+5:3d}: "+" ".join("  -- " if v is None else f"{v:5.2f}" for v in line))
out["rows"]=rows
json.dump(out,open("polar_degree.json","w"),indent=1)
