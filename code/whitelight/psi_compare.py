"""PSI MAS time-evolving model (eclipse_2026_master1, dumps 2826/2827 = 18:00/19:00 UT) vs the eclipse: K brightness, azimuthal
structure (streamer positions) and fine-structure tilts computed with the same structure-tensor method."""
import numpy as np, json
from astropy.io import fits
from scipy import ndimage
import orient_polar as OP, ne_atlas as NA
PS="DATA/work/psi/"
w1=(29+17/60.)/60.   # 18:29:17 between 18:00 and 19:00
def load(p):
    a=fits.getdata(PS+f"{p}_002826.fits").astype(np.float64); b=fits.getdata(PS+f"{p}_002827.fits").astype(np.float64); h=fits.getheader(PS+f"{p}_002826.fits")
    return (1-w1)*a+w1*b, h
tB,h=load("b"); pB,_=load("pb")
rs_as=np.degrees(h['RSUN_REF']/h['DSUN_OBS'])*3600; cd=h['CDELT1']; cx=h['CRPIX1']-1; cy=h['CRPIX2']-1
print("model Rsun",rs_as,"arcsec; px",rs_as/cd)
def polar_model(A,PA,RR):
    P,R=np.meshgrid(np.radians(PA),RR)
    x=cx-R*rs_as*np.sin(P)/cd; y=cy+R*rs_as*np.cos(P)/cd
    return ndimage.map_coordinates(A,[y,x],order=1,cval=np.nan)
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy")
MtB=polar_model(tB,PA,RR); MpB=polar_model(pB,PA,RR)
np.save("polar_psi_tB.npy",MtB.astype(np.float32)); np.save("polar_psi_pB.npy",MpB.astype(np.float32))
# observed K corona = (rate-bg)/C - F
Pp=np.load("polar_hdr6.npy"); Pbg=np.load("polar_bg.npy")
Kobs=(Pp-Pbg)/NA.B.C_CAL-NA.F_corona(RR[:,None],PA[None,:])
out={"model_rsun_arcsec":rs_as}
# 1) brightness ratio model/obs by sector and radius
SECT={"S hole":(185,215),"SE str":(146,158),"N pole":(345,15),"NE":(20,45),"NW str":(305,335),"W":(255,285)}
def insect(pa,a,b): return ((pa>=a)&(pa<b)) if a<b else ((pa>=a)|(pa<b))
rat={}
for s,(a,b) in SECT.items():
    sm=insect(PA,a,b); rr=[]
    for r in (1.3,1.5,1.8,2.0,2.3,2.6):
        i=np.argmin(abs(RR-r)); o=np.nanmean(Kobs[i,sm]); m=np.nanmean(MtB[i,sm]); cov=np.isfinite(Kobs[i,sm]).mean()
        if cov>0.7 and o>0: rr.append((r,float(o),float(m),float(m/o)))
    rat[s]=rr; print(s,[(r,f"{o:.2e}",f"{m:.2e}",round(q,2)) for r,o,m,q in rr])
out['ratio_model_over_obs']=rat
# 2) azimuthal structure: normalise each radius by its azimuthal median (NRGF-like), cross-correlate model vs obs per radius band
def nrgf(A):
    med=np.nanmedian(A,axis=1,keepdims=True); sd=np.nanstd(A,axis=1,keepdims=True); return (A-med)/sd
lag={}
for (r0,r1) in ((1.4,1.6),(1.6,1.8),(1.8,2.0),(2.0,2.3),(2.3,2.7),(2.7,3.2)):
    s=(RR>=r0)&(RR<r1)
    o=np.nanmean(np.log(np.where(Kobs[s]>0,Kobs[s],np.nan)),axis=0); m=np.nanmean(np.log(MtB[s]),axis=0)
    ok=np.isfinite(o)&np.isfinite(m)
    if ok.sum()<100: continue
    # detrend with 30-deg running mean (keeps streamer-scale structure), circular
    def hp(x,okk,w=30):
        xx=np.where(okk,x,0.0); k=int(w/0.25)
        num=ndimage.uniform_filter1d(xx,k,mode='wrap'); den=ndimage.uniform_filter1d(okk.astype(float),k,mode='wrap')
        return np.where(okk,x-num/np.maximum(den,1e-6),np.nan)
    oh=hp(o,ok,60); mh=hp(m,ok,60)
    best=None; cc=[]
    for L in np.arange(-40,40.25,0.25):
        sh=int(round(L/0.25)); mm=np.roll(mh,sh); k=np.isfinite(oh)&np.isfinite(mm)
        c=np.corrcoef(oh[k],mm[k])[0,1] if k.sum()>50 else np.nan; cc.append((float(L),float(c)))
        if np.isfinite(c) and (best is None or c>best[1]): best=(float(L),float(c))
    c0=[c for L,c in cc if L==0.0][0]
    lag[f"{r0}-{r1}"]=dict(best_lag_deg=best[0],ncc_best=best[1],ncc_zero=c0,coverage_deg=float(ok.sum()*0.25))
    print(f"r {r0}-{r1}: coverage {ok.sum()*0.25:.0f} deg, NCC at 0 lag {c0:+.2f}, best lag {best[0]:+.2f} deg (NCC {best[1]:+.2f})  [+lag = model shifted to larger PA]")
out['azimuthal_xcorr']=lag
# 3) model tilt maps with the same method on the same PA/r grid as the observations
DPA=0.1; DR=0.004; PA2=np.arange(0,360,DPA); RR2=np.arange(1.0,3.6,DR)
Mt2=polar_model(tB,PA2,RR2); Lm=np.log(Mt2)
Lobs=np.load("orient_logI_polar.npy")
for tag,kw in {"fine":dict(hp_pa_deg=4.0,si_deg=0.8,si_r=0.03),"medium":dict(hp_pa_deg=8.0,si_deg=1.5,si_r=0.05),"coarse":dict(hp_pa_deg=15.0,si_deg=3.0,si_r=0.08)}.items():
    # (a) full model  (b) model masked like the observation (same coverage) to reproduce edge effects
    for mtag,LL in (("full",Lm),("masked",np.where(np.isfinite(Lobs),Lm,np.nan))):
        d,c,e=OP.analyse(PA2,RR2,LL,**kw)
        np.savez(f"orientP_psi_{mtag}_{tag}.npz",PA=PA2,RR=RR2,delta=d.astype(np.float32),coh=c.astype(np.float32))
    print("model tilt maps",tag,"done",flush=True)
json.dump(out,open("psi_compare.json","w"),indent=1)
