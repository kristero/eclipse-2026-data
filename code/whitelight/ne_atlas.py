"""Electron-density / scale-height-temperature atlas versus position angle from the eclipse brightness alone.
K corona = (rate - background)/C - F corona; n_e(r) = sum_i c_i r^-d_i (c_i >= 0, NNLS on relative residuals) with
precomputed Thomson (van de Hulst/Billings) total-brightness kernels; local spherical symmetry per PA bin."""
import numpy as np, json, sys
from scipy.optimize import nnls
import thomson as T, base as B
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); Pp=np.load("polar_hdr6.npy"); Pbg=np.load("polar_bg.npy")
import os
# optional brightness correction (differential extinction + illumination gradient), see make_extcorr.py
CORR=np.load(os.environ["EXTCORR"]) if os.environ.get("EXTCORR") else np.ones_like(Pp)
EXPS=np.array([2.,3.,4.,5.,6.,7.,8.,10.,12.,14.,16.])
RHO=np.arange(1.0,4.6,0.005)
try:
    KER=np.load("tb_kernels.npy")
except FileNotFoundError:
    KER=np.array([T.los(lambda r,d=d: r**-d, RHO, u=0.60, zmax=40.0, nz=3000)[1] for d in EXPS]); np.save("tb_kernels.npy",KER)
def F_corona(r,pa,scale=1.0,flat=0.0):
    """Baumbach-Allen F term (equatorial); optional flattening: polar F = (1-flat) x equatorial"""
    lat=np.radians(90-np.abs(((pa+90)%180)-90))   # heliographic latitude proxy from PA (|lat| = distance from the E/W axis)
    # Allen (1947) Eq. 3: J_F = 0.0532e-6 rho^-2.5 in units of the CENTRAL solar intensity; divided by 0.77 (mean/central) -> mean solar brightness
    return scale*(0.0532e-6/0.77)*r**-2.5*(1.0-flat*np.sin(lat)**2)
def ne_of(c,r): return np.sum(c[:,None]*np.asarray(r)[None,:]**(-EXPS[:,None]),axis=0)
def T_of(c,r):
    n=ne_of(c,r); dn=np.sum(-EXPS[:,None]*c[:,None]*np.asarray(r)[None,:]**(-EXPS[:,None]-1),axis=0)
    return 0.61*2.312e7/(np.asarray(r)**2*np.abs(dn/n))
def fit_profile(rho,Bk,wt=None):
    A=np.interp(rho,RHO,KER[0])[:,None]*0
    A=np.stack([np.interp(rho,RHO,KER[i]) for i in range(len(EXPS))],axis=1)/Bk[:,None]
    if wt is not None: A=A*wt[:,None]; b=wt.copy()
    else: b=np.ones(len(rho))
    sc=A.max(0); c,res=nnls(A/sc,b); c=c/sc
    model=np.stack([np.interp(rho,RHO,KER[i]) for i in range(len(EXPS))],axis=1)@c
    return c, float(np.sqrt(np.mean((np.log(model/Bk))**2)))
def run(bg_scale=1.0,F_scale=1.0,F_flat=0.0,C=B.C_CAL,width=4.0,step=2.0,rmax_cap=3.4,verbose=False):
    Bc=(Pp-bg_scale*Pbg)/C*CORR
    rows=[]
    for pa0 in np.arange(0,360,step):
        d=((PA-pa0+180)%360)-180; sel=np.abs(d)<width/2
        blk=Bc[:,sel]; cov=np.isfinite(blk).mean(1)
        with np.errstate(all='ignore'): prof=np.nanmean(blk,axis=1); bgp=np.nanmean(bg_scale*Pbg[:,sel],axis=1)/C
        Kt=prof-F_corona(RR,pa0,F_scale,F_flat)
        ok=(cov>0.8)&np.isfinite(prof)&(prof>0.5*bgp)&(Kt>0.25*prof)&(RR<=rmax_cap)
        # keep the longest contiguous run
        idx=np.nonzero(ok)[0]
        if idx.size<20: rows.append(dict(pa=float(pa0),ok=False)); continue
        brk=np.nonzero(np.diff(idx)>3)[0]; segs=np.split(idx,brk+1); seg=max(segs,key=len)
        if len(seg)<20: rows.append(dict(pa=float(pa0),ok=False)); continue
        rho=RR[seg]; Bk=Kt[seg]
        c,rms=fit_profile(rho[::2],Bk[::2])
        r_eval=np.array([1.2,1.3,1.4,1.5,1.6,1.8,2.0,2.2,2.5,2.8,3.0])
        inr=(r_eval>=rho.min()-1e-6)&(r_eval<=rho.max()+1e-6)
        ne=ne_of(c,r_eval); Th=T_of(c,r_eval)
        rmid=0.5*(rho.min()+rho.max())
        # local brightness fall-off index of the K corona over the fitted range
        nfit=float(-np.polyfit(np.log(rho),np.log(Bk),1)[0])
        rows.append(dict(pa=float(pa0),ok=True,rmin=float(rho.min()),rmax=float(rho.max()),rms_dex=rms/np.log(10),
                         ne={f"{x:.1f}":(float(v) if k else None) for x,v,k in zip(r_eval,ne,inr)},
                         T={f"{x:.1f}":(float(v) if k else None) for x,v,k in zip(r_eval,Th,inr)},
                         T_mid=float(T_of(c,np.array([rmid]))[0]),r_mid=float(rmid),n_K=nfit,coef=c.tolist()))
    return rows
if __name__=="__main__":
    out={}
    out['nominal']=run()
    for tag,kw in {"bg_lo":dict(bg_scale=0.85),"bg_hi":dict(bg_scale=1.15),"F_lo":dict(F_scale=0.7),"F_hi":dict(F_scale=1.3),"F_flat":dict(F_flat=0.4),"C_lo":dict(C=B.C_CAL*0.7),"C_hi":dict(C=B.C_CAL*1.3)}.items():
        out[tag]=run(**kw); print(tag,"done",flush=True)
    json.dump(out,open("ne_atlas.json","w"))
    # quick report for classic sectors
    def sect(rows,a,b,key,r):
        v=[x[key][r] for x in rows if x['ok'] and (((x['pa']-a)%360)<=((b-a)%360)) and x[key].get(r) is not None]
        return (np.median(v),len(v)) if v else (None,0)
    for name,a,b in (("S hole",185,215),("SE str",146,158),("N pole",345,15),("NE",20,45),("NW str",305,335),("W",255,285)):
        for r in ("1.3","1.5","2.0"):
            ne,nn=sect(out['nominal'],a,b,'ne',r); Tm,_=sect(out['nominal'],a,b,'T',r)
            if ne: print(f"{name:7s} r={r} n_e={ne:.2e} T={Tm/1e6:.2f} MK (bins {nn})")
