"""Rebuild the structure-tensor tilt maps (orientP_*.npz) from the delivered HDR (output frame) with per-video seam masks."""
import numpy as np, json, time
import base as B, solgeom as G, orient_polar as OP
t0=time.time()
H=B.load_output()
valid,valid0,seam,r,pa,fp=B.output_valid(H)
np.save("out_valid.npy",valid); np.save("out_seam.npy",seam)
print("valid frac",valid.mean(),"seam frac",seam.mean(),"t",round(time.time()-t0,1),flush=True)
PA,RR,L=OP.polar_logI(H,valid)
np.save("orient_logI_polar.npy",L.astype(np.float32))
out={}
for tag,kw in {"fine":dict(hp_pa_deg=4.0,si_deg=0.8,si_r=0.03),"medium":dict(hp_pa_deg=8.0,si_deg=1.5,si_r=0.05),"coarse":dict(hp_pa_deg=15.0,si_deg=3.0,si_r=0.08)}.items():
    d,c,e=OP.analyse(PA,RR,L,**kw)
    np.savez(f"orientP_{tag}.npz",PA=PA,RR=RR,delta=d.astype(np.float32),coh=c.astype(np.float32),energy=e.astype(np.float32))
    rows=[]
    for a in np.arange(1.2,3.4,0.1):
        sel=(RR>=a)&(RR<a+0.1); dd=d[sel]; cc=c[sel]; mm=np.isfinite(dd)&(cc>0.3)
        if mm.sum()<3000: rows.append([float(a),None,None,None,int(mm.sum())]); continue
        x=np.abs(dd[mm]); w=cc[mm]; o=np.argsort(x); cw=np.cumsum(w[o]); med=float(x[o][np.searchsorted(cw,0.5*cw[-1])])
        rows.append([float(a),med,float(np.average(dd[mm],weights=w)),float(w[x<5].sum()/w.sum()),int(mm.sum())])
    out[tag]=rows
    print(tag,[(round(x[0],1),None if x[1] is None else round(x[1],1),None if x[2] is None else round(x[2],1)) for x in rows],"t",round(time.time()-t0,1),flush=True)
json.dump(out,open("orientP_summary.json","w"),indent=1)
