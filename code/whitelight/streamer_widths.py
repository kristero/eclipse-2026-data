"""Streamer axis PA and angular width (Gaussian FWHM over a linear baseline) versus height from the calibrated brightness."""
import numpy as np, json
from scipy import optimize
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); PB=np.load("polar_B.npy")
STR={"NW":(300,345,322),"SE":(130,172,151),"W1":(252,282,266),"W2":(283,310,296),"SW":(225,262,245),"E":(70,120,95)}
out={}
for name,(a,b,p0) in STR.items():
    sel=(PA>=a)&(PA<=b); pa=PA[sel]; rows=[]
    for r in np.arange(1.35,2.9,0.05):
        s=(RR>=r-0.025)&(RR<r+0.025)
        prof=np.nanmean(PB[np.ix_(s,sel)],axis=0); ok=np.isfinite(prof)&(prof>0)
        if ok.mean()<0.9: continue
        y=np.log(prof[ok]); x=pa[ok]
        f=lambda p: p[0]+p[1]*(x-p0)+p[2]*np.exp(-0.5*((x-p[3])/p[4])**2)-y
        try:
            fit=optimize.least_squares(f,[y.min(),0,y.max()-y.min(),p0,5.0],bounds=([-40,-1,0,a,0.8],[0,1,5,b,25]))
        except Exception: continue
        c,s1,amp,cen,sig=fit.x
        if amp<0.05 or cen<=a+1 or cen>=b-1: continue
        rows.append(dict(r=round(float(r),3),pa=float(cen),fwhm_deg=float(2.355*sig),contrast=float(np.exp(amp)),fwhm_rsun=float(np.radians(2.355*sig)*r)))
    out[name]=rows
    print(name," ".join(f"{x['r']:.2f}:{x['pa']:.1f}/{x['fwhm_deg']:.1f}deg(x{x['contrast']:.2f})" for x in rows))
json.dump(out,open("streamer_widths.json","w"),indent=1)
