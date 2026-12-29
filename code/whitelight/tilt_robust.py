"""Edge-robust tilt statistics: keep only pixels where the MHD-model tilt computed with the observation's coverage mask equals the
full-coverage model tilt (|diff|<TOL), i.e. where coverage edges do not affect the method; compare obs, MHD model and PFSS (LOS)."""
import numpy as np, json
from scipy import ndimage
TOL=4.0
SECT={"N (330-30)":(330,30),"NE (20-70)":(20,70),"NW (290-340)":(290,340),"W (245-300)":(245,300),"SE (125-165)":(125,165),"S hole (160-220)":(160,220)}
def insect(pa,a,b): return ((pa>=a)&(pa<b)) if a<b else ((pa>=a)|(pa<b))
def circmean(d,w):
    a=np.radians(d); return float(0.5*np.degrees(np.arctan2((w*np.sin(2*a)).sum(),(w*np.cos(2*a)).sum())))
def wmed(x,w):
    o=np.argsort(x); cw=np.cumsum(w[o]); return float(x[o][np.searchsorted(cw,0.5*cw[-1])])
RR=np.arange(1.0,3.6,0.004); PA=np.arange(0,360,0.1); P,R=np.meshgrid(PA,RR)
X=-R*np.sin(np.radians(P)); Y=R*np.cos(np.radians(P))
def pfss_on_grid(rss,key="delta_los"):
    z=np.load(f"pfss_los_rss{rss}.npz"); xg=z['x']; Dm=z[key]
    i=(Y-xg[0])/(xg[1]-xg[0]); j=(X-xg[0])/(xg[1]-xg[0])
    c2=np.where(np.isfinite(Dm),np.cos(2*np.radians(Dm)),0.0); s2=np.where(np.isfinite(Dm),np.sin(2*np.radians(Dm)),0.0); mm=np.isfinite(Dm).astype(float)
    ic=ndimage.map_coordinates(c2,[i,j],order=1); is_=ndimage.map_coordinates(s2,[i,j],order=1); im=ndimage.map_coordinates(mm,[i,j],order=1)
    return np.where(im>0.5,0.5*np.degrees(np.arctan2(is_,ic)),np.nan)
PF={rss:pfss_on_grid(rss) for rss in (2.0,2.5,3.0,3.5)}
res={}
for tag in ("fine","medium","coarse"):
    o=np.load(f"orientP_{tag}.npz"); D=o['delta']; C=o['coh']
    mm=np.load(f"orientP_psi_masked_{tag}.npz")['delta']; mf=np.load(f"orientP_psi_full_{tag}.npz"); Mf=mf['delta']; Cf=mf['coh']
    robust=np.isfinite(mm)&np.isfinite(Mf)&(np.abs((mm-Mf+90)%180-90)<TOL)
    sel=np.isfinite(D)&(C>0.3)&robust
    np.save(f"tilt_robust_mask_{tag}.npy",sel)
    res[tag]={}
    for s,(a,b) in SECT.items():
        rows=[]
        for r0 in np.arange(1.2,3.4,0.1):
            m=sel&(R>=r0)&(R<r0+0.1)&insect(P,a,b)
            if m.sum()<800: continue
            w=C[m]; ob=D[m]
            row=dict(r=round(float(r0+0.05),3),n=int(m.sum()),obs_mean=circmean(ob,w),obs_absmed=wmed(np.abs(ob),w),
                     mhd_mean=circmean(Mf[m],w),mhd_absmed=wmed(np.abs(Mf[m]),w),corr_mhd=float(np.corrcoef(ob,Mf[m])[0,1]))
            for rss,Dp in PF.items():
                q=Dp[m]; k=np.isfinite(q)
                if k.sum()>200:
                    row[f"pfss{rss}_mean"]=circmean(q[k],w[k]); row[f"pfss{rss}_corr"]=float(np.corrcoef(ob[k],q[k])[0,1]) if np.std(q[k])>0 else None
            rows.append(row)
        res[tag][s]=rows
    # global radialisation of obs (robust pixels) and full MHD model (all pixels with coh>0.3) per radius
    gl=[]
    for r0 in np.arange(1.2,3.4,0.1):
        b_=(R>=r0)&(R<r0+0.1)
        m=sel&b_; mfm=b_&np.isfinite(Mf)&(Cf>0.3)
        row=dict(r=round(float(r0+0.05),3))
        if m.sum()>800: row.update(obs_absmed=wmed(np.abs(D[m]),C[m]),obs_n=int(m.sum()))
        if mfm.sum()>800: row.update(mhd_full_absmed=wmed(np.abs(Mf[mfm]),Cf[mfm]))
        for rss,Dp in PF.items():
            q=b_&np.isfinite(Dp)
            if q.sum()>800: row[f"pfss{rss}_absmed_all"]=float(np.median(np.abs(Dp[q])))
        gl.append(row)
    res[tag]['radialisation']=gl
json.dump(res,open("tilt_robust.json","w"),indent=1)
for tag in ("medium","coarse"):
    print("=====",tag,"robust fraction of obs pixels",round(float(np.load(f"tilt_robust_mask_{tag}.npy").sum()),0))
    for s in SECT:
        rows=res[tag][s]
        if rows: print(f"{s:16s}"+" ".join(f"{x['r']:.2f}:{x['obs_mean']:+.0f}|{x['mhd_mean']:+.0f}|{x.get('pfss2.5_mean',np.nan):+.0f}" for x in rows))
    print("radialisation |tilt| obs / MHD-full / PFSS2.5:"," ".join(f"{x['r']:.2f}:{x.get('obs_absmed',np.nan):.0f}/{x.get('mhd_full_absmed',np.nan):.0f}/{x.get('pfss2.5_absmed_all',np.nan):.0f}" for x in res[tag]['radialisation']))
