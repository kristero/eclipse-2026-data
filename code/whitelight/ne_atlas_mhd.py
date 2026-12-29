"""Same NNLS Thomson inversion applied to the PSI model K-corona tB (full azimuthal coverage 1.05-3.5 Rsun and restricted to the eclipse coverage)."""
import numpy as np, json
import ne_atlas as NA
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); M=np.load("polar_psi_tB.npy"); Pp=np.load("polar_hdr6.npy")
r_eval=np.array([1.2,1.3,1.4,1.5,1.6,1.8,2.0,2.2,2.5,2.8,3.0])
def run(mask_like_obs=False,width=4.0,step=2.0):
    rows=[]
    for pa0 in np.arange(0,360,step):
        d=((PA-pa0+180)%360)-180; sel=np.abs(d)<width/2
        prof=np.nanmean(M[:,sel],axis=1)
        ok=np.isfinite(prof)&(RR>=1.08)&(RR<=3.4)
        if mask_like_obs:
            cov=np.isfinite(Pp[:,sel]).mean(1); ok&=cov>0.8
        idx=np.nonzero(ok)[0]
        if idx.size<20: rows.append(dict(pa=float(pa0),ok=False)); continue
        brk=np.nonzero(np.diff(idx)>3)[0]; seg=max(np.split(idx,brk+1),key=len)
        rho=RR[seg]; Bk=prof[seg]
        c,rms=NA.fit_profile(rho[::2],Bk[::2])
        inr=(r_eval>=rho.min()-1e-6)&(r_eval<=rho.max()+1e-6)
        rows.append(dict(pa=float(pa0),ok=True,rmin=float(rho.min()),rmax=float(rho.max()),rms_dex=rms/np.log(10),
            ne={f"{x:.1f}":(float(v) if k else None) for x,v,k in zip(r_eval,NA.ne_of(c,r_eval),inr)},
            T={f"{x:.1f}":(float(v) if k else None) for x,v,k in zip(r_eval,NA.T_of(c,r_eval),inr)}))
    return rows
out=dict(full=run(False),obs_cov=run(True))
json.dump(out,open("ne_atlas_mhd.json","w"))
obs=json.load(open("ne_atlas.json"))['nominal']
def sect(rows,a,b,key,r):
    v=[x[key][r] for x in rows if x['ok'] and (((x['pa']-a)%360)<=((b-a)%360)) and x[key].get(r) is not None]
    return (float(np.median(v)),len(v)) if v else (None,0)
for name,a,b in (("S hole",185,215),("SE str",146,158),("N pole",345,15),("NE",20,45),("NW str",305,335),("W",255,285),("E str",80,100)):
    for r in ("1.3","1.5","2.0","2.5"):
        o,_=sect(obs,a,b,'ne',r); m,_=sect(out['obs_cov'],a,b,'ne',r); mf,_=sect(out['full'],a,b,'ne',r)
        To,_=sect(obs,a,b,'T',r); Tm,_=sect(out['full'],a,b,'T',r)
        if o or mf: print(f"{name:7s} r={r}: n_e obs {o if o is None else f'{o:.2e}'}  MHD(obs cov) {m if m is None else f'{m:.2e}'}  MHD(full) {mf if mf is None else f'{mf:.2e}'} | T obs {None if To is None else round(To/1e6,2)} MHD {None if Tm is None else round(Tm/1e6,2)}")
