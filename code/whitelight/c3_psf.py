"""Scattered-light kernel measured from the growing chromospheric/photospheric light before C3 (difference frames)."""
import numpy as np, sys, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"../ser")
from serio import SER
from scipy import ndimage
import importlib.util
spec=importlib.util.spec_from_file_location("cf","../ser/calframes.py"); cf=importlib.util.module_from_spec(spec); spec.loader.exec_module(cf)
s=SER("2026-08-12-1829_6-U-G-Jup.ser")
rows=np.load("c3_rows.npy")            # i, t, cx, cy, r, rms, n, satfrac, sky
cen={int(a[0]):(a[2],a[3]) for a in rows}
LUT=cf.LUT
b=2
def frame(i):
    Z=s.frame(i); L=LUT[Z]-5.0; sat=ndimage.maximum_filter(Z>=65000,size=5)
    L=ndimage.uniform_filter(L,b)[::b,::b]; sat=ndimage.maximum_filter(sat,size=b)[::b,::b]
    return L,sat
def aligned(i,ref_c):
    L,sat=frame(i); dx=(cen[i][0]-ref_c[0])/b; dy=(cen[i][1]-ref_c[1])/b
    L=ndimage.shift(L,(-dy,-dx),order=1,mode='constant',cval=np.nan); sat=ndimage.shift(sat.astype(float),(-dy,-dx),order=0,mode='constant',cval=1)>0.5
    return L,sat
ref_c=cen[59]
R0=[];S0=[]
for i in range(56,60):
    L,sat=aligned(i,ref_c); R0.append(L); S0.append(sat)
ref=np.nanmean(R0,axis=0); refsat=np.any(S0,axis=0)
Rm=776.0; ang=np.radians(47.0)
c3x,c3y=(ref_c[0]+Rm*np.cos(ang))/b,(ref_c[1]+Rm*np.sin(ang))/b
mcx,mcy=ref_c[0]/b,ref_c[1]/b
H,W=ref.shape; yy,xx=np.mgrid[0:H,0:W]
rho=np.hypot(xx-c3x,yy-c3y)*b*1.2619     # arcsec from the C3 point
onmoon=np.hypot(xx-mcx,yy-mcy)*b<0.97*Rm
out={}
fig,ax=plt.subplots(1,2,figsize=(13,5))
for i in (80,90,100,108,116):
    L,sat=aligned(i,ref_c); D=L-ref; bad=sat|refsat|~np.isfinite(D)
    t=rows[rows[:,0]==i][0,1]
    bins=np.geomspace(60,3500,30); prof=[];prof_m=[]
    for a,c in zip(bins[:-1],bins[1:]):
        m=(~bad)&(rho>=a)&(rho<c)
        prof.append(np.nanmedian(D[m]) if m.sum()>50 else np.nan)
        mm=m&onmoon; prof_m.append(np.nanmedian(D[mm]) if mm.sum()>50 else np.nan)
    bc=np.sqrt(bins[:-1]*bins[1:])
    ax[0].loglog(bc,np.array(prof)/50.0,'o-',ms=3,label=f"frame {i} (t={t:.2f}s) all")
    ax[0].loglog(bc,np.array(prof_m)/50.0,'x--',ms=3,color=ax[0].lines[-1].get_color(),label=f"   on Moon")
    ok=np.isfinite(prof_m)&(bc>300)&(bc<1500)&(np.array(prof_m)>0)
    if ok.sum()>3:
        p=np.polyfit(np.log(bc[ok]),np.log(np.array(prof_m)[ok]),1); out[i]=dict(t=float(t),alpha_moon=float(-p[0]))
    ok2=np.isfinite(prof)&(bc>300)&(bc<3000)&(np.array(prof)>0)
    if ok2.sum()>3:
        p2=np.polyfit(np.log(bc[ok2]),np.log(np.array(prof)[ok2]),1); out.setdefault(i,{})['alpha_all']=float(-p2[0])
    if i==100:
        ax[1].imshow(np.where(bad,np.nan,D/50.0),cmap='magma',vmin=0,vmax=np.nanpercentile(D[~bad],99)/50.0); ax[1].plot(c3x,c3y,'c+',ms=15); ax[1].set_title(f"frame {i} minus frames 56-59 (L/ms), + = C3 arc centre")
ax[0].set_xlabel('distance from C3 point (arcsec)'); ax[0].set_ylabel('brightening since t=34.4 s (L/ms)'); ax[0].legend(fontsize=6)
xx_=np.geomspace(100,3000,10); ax[0].loglog(xx_,30*(xx_/300)**-1.25,'k:',label='theta^-1.25'); ax[0].loglog(xx_,30*(xx_/300)**-2,'k--',label='theta^-2'); ax[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig("c3_psf.png",dpi=70)
print(json.dumps(out,indent=1)); json.dump(out,open("c3_psf.json","w"),indent=1)
