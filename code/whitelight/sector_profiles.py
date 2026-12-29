"""Sector-averaged K-corona profiles -> n_e(r), T_H(r) (NNLS Thomson inversion) with systematic variants; same for the MHD model."""
import numpy as np, json
import ne_atlas as NA, base as B
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); Pp=np.load("polar_hdr6.npy"); Pbg=np.load("polar_bg.npy"); M=np.load("polar_psi_tB.npy")
SECT={"S coronal hole":(185,215),"SE streamer":(146,158),"NW streamer":(305,335),"W streamer":(255,285),"NE":(20,45),"N polar region":(345,15)}
def insect(a,b): return ((PA>=a)&(PA<b)) if a<b else ((PA>=a)|(PA<b))
VAR={"nominal":{},"bg_lo":dict(bg=0.85),"bg_hi":dict(bg=1.15),"F_lo":dict(F=0.7),"F_hi":dict(F=1.3),"F_flat":dict(flat=0.4)}
rgrid=np.round(np.arange(1.15,3.31,0.01),3)
out={}
for name,(a,b) in SECT.items():
    sm=insect(a,b); pa_c=((a+((b-a)%360)/2))%360
    res={}
    for vn,kw in VAR.items():
        Bc=(Pp[:,sm]-kw.get('bg',1.0)*Pbg[:,sm])/B.C_CAL*NA.CORR[:,sm]
        cov=np.isfinite(Bc).mean(1); prof=np.nanmean(Bc,axis=1); bgp=np.nanmean(kw.get('bg',1.0)*Pbg[:,sm],axis=1)/B.C_CAL
        Kt=prof-NA.F_corona(RR,pa_c,kw.get('F',1.0),kw.get('flat',0.0))
        ok=(cov>0.8)&np.isfinite(prof)&(prof>0.5*bgp)&(Kt>0.25*prof)&(RR<=3.3)
        idx=np.nonzero(ok)[0]
        if idx.size<15: continue
        seg=max(np.split(idx,np.nonzero(np.diff(idx)>3)[0]+1),key=len)
        rho=RR[seg]; Bk=Kt[seg]
        c,rms=NA.fit_profile(rho[::2],Bk[::2])
        inr=(rgrid>=rho.min())&(rgrid<=rho.max())
        res[vn]=dict(rmin=float(rho.min()),rmax=float(rho.max()),rms_dex=rms/np.log(10),r=rgrid[inr].tolist(),ne=NA.ne_of(c,rgrid[inr]).tolist(),T=NA.T_of(c,rgrid[inr]).tolist(),coef=c.tolist(),
                   n_B=float(-np.polyfit(np.log(rho),np.log(Bk),1)[0]))
    # MHD model, same sector, full radial range 1.1-3.3 and restricted to the eclipse range
    prof=np.nanmean(M[:,sm],axis=1); ok=np.isfinite(prof)&(RR>=1.08)&(RR<=3.3)
    c,rms=NA.fit_profile(RR[ok][::2],prof[ok][::2])
    g=(rgrid>=1.1)
    res['mhd']=dict(r=rgrid[g].tolist(),ne=NA.ne_of(c,rgrid[g]).tolist(),T=NA.T_of(c,rgrid[g]).tolist())
    out[name]=res
    nom=res.get('nominal')
    if nom:
        def at(x,key='ne',d=nom): 
            r=np.array(d['r']); v=np.array(d[key]); return float(np.interp(x,r,v)) if r.min()<=x<=r.max() else None
        vals=[at(1.5,d=res[v]) for v in res if v not in ('mhd',) and at(1.5,d=res[v]) is not None]
        print(f"{name:15s} r {nom['rmin']:.2f}-{nom['rmax']:.2f}  n_e(1.5)={at(1.5)}  range {min(vals) if vals else None}-{max(vals) if vals else None}  T(1.5)={at(1.5,'T')}  n_B={nom['n_B']:.2f} rms {nom['rms_dex']:.3f} dex | MHD n_e(1.5)={at(1.5,d=res['mhd']):.3g}")
json.dump(out,open("sector_profiles.json","w"))
