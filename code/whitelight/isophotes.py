"""Isophote radii R(PA) of the calibrated (background-corrected K+F) brightness for a set of levels; Ludendorff-type flattening."""
import numpy as np, json
from scipy import ndimage
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); PB=np.load("polar_B.npy"); import os
if os.environ.get("EXTCORR"): PB=PB*np.load(os.environ["EXTCORR"])  # differential extinction + illumination gradient
# smooth over +-2.5 deg and 0.02 R
m=np.isfinite(PB)
num=ndimage.gaussian_filter(np.where(m,np.log10(np.where(PB>0,PB,1e-12)),0),(2,5),mode=('nearest','wrap')); den=ndimage.gaussian_filter(m.astype(float),(2,5),mode=('nearest','wrap'))
L=np.where(m&(den>0.6),num/np.maximum(den,1e-6),np.nan)
levels=np.arange(-8.4,-6.39,0.1)
iso={}
for lv in levels:
    Rv=np.full(len(PA),np.nan)
    for j in range(len(PA)):
        col=L[:,j]; ok=np.isfinite(col)
        if ok.sum()<10: continue
        # first crossing from above going outward, only if the crossing lies inside the covered (unsaturated) range
        idx=np.nonzero(ok)[0]; c=col[idx]
        k=np.nonzero((c[:-1]>=lv)&(c[1:]<lv))[0]
        if k.size==0: continue
        i=k[0]; r0,r1=RR[idx[i]],RR[idx[i+1]]; v0,v1=c[i],c[i+1]
        if idx[i+1]-idx[i]>2: continue
        Rv[j]=r0+(lv-v0)*(r1-r0)/(v1-v0)
    iso[f"{lv:.1f}"]=Rv
def axis_radius(Rv,pa0,half=5):
    d=((PA-pa0+180)%360)-180; s=np.abs(d)<=half; v=Rv[s]; ok=np.isfinite(v)
    return float(np.median(v[ok])) if ok.mean()>0.6 else None
rows=[]
for lv,Rv in iso.items():
    N=axis_radius(Rv,0); S=axis_radius(Rv,180); E=axis_radius(Rv,90); W=axis_radius(Rv,270)
    cov=float(np.isfinite(Rv).mean())
    row=dict(level=float(lv),N=N,E=E,S=S,W=W,coverage=cov)
    if None not in (N,S,E,W): row['eps']=(E+W)/(N+S)-1; row['r_mean']=(N+S+E+W)/4
    rows.append(row)
    print(row)
json.dump(dict(rows=rows,iso={k:[None if not np.isfinite(x) else float(x) for x in v[::4]] for k,v in iso.items()},pa=PA[::4].tolist()),open("isophotes.json","w"))
