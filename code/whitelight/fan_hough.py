"""Local line-integral ("Hough") tilt of plumes/rays in the south polar hole: for each (PA0, r_ref) find the tilt delta whose
constant-tilt path (phi = phi0 + tan(delta) ln(r/r_ref)) maximises |mean high-pass|. Fit fan models to tilt(PA)."""
import numpy as np, json
from scipy import ndimage, optimize
H=np.load("shole_hp.npy"); DPA=0.05; DR=0.002
PA=np.arange(140,240,DPA); RR=np.arange(1.12,1.72,DR)
TILTS=np.arange(-60,60.5,1.0)
HALF=0.08   # radial half-window (R_sun)
out={}
for rref in (1.22,1.30,1.38,1.46,1.54,1.62):
    rows=np.nonzero(np.abs(RR-rref)<=HALF)[0]
    best_t=np.full(len(PA),np.nan); best_s=np.full(len(PA),np.nan); nvalid=np.zeros(len(PA))
    S=np.full((len(TILTS),len(PA)),np.nan)
    for k,tt in enumerate(TILTS):
        acc=np.zeros(len(PA)); cnt=np.zeros(len(PA))
        for i in rows:
            sh=np.degrees(np.tan(np.radians(tt))*np.log(RR[i]/rref))/DPA   # shift in PA pixels
            row=H[i]; ok=np.isfinite(row)
            v=ndimage.shift(np.where(ok,row,0.0),-sh,order=1,mode='constant',cval=0.0)
            w=ndimage.shift(ok.astype(float),-sh,order=1,mode='constant',cval=0.0)
            acc+=v; cnt+=w
        S[k]=np.where(cnt>=0.8*len(rows),acc/np.maximum(cnt,1e-9),np.nan)
    A=np.abs(S); A[~np.isfinite(A)]=-1
    kb=np.argmax(A,axis=0); sb=S[kb,np.arange(len(PA))]
    good=A.max(0)>0
    best_t=np.where(good,TILTS[kb],np.nan); best_s=np.where(good,sb,np.nan)
    # noise: std of S over tilts far from the best (proxy)
    out[f"{rref:.2f}"]=dict(pa=PA[::5].tolist(),tilt=best_t[::5].tolist(),S=best_s[::5].tolist())
    # summary in 5-deg bins, weighting by |S|
    line=[]
    for p0 in range(145,236,5):
        s=(PA>=p0)&(PA<p0+5)&np.isfinite(best_t)
        if s.sum()<20: line.append(f"{p0+2.5:.0f}: --"); continue
        w=np.abs(best_s[s]); a=np.radians(best_t[s])
        mean=0.5*np.degrees(np.arctan2((w*np.sin(2*a)).sum(),(w*np.cos(2*a)).sum()))
        line.append(f"{p0+2.5:.0f}:{mean:+.0f}")
    print(f"r_ref {rref:.2f}: "+" ".join(line),flush=True)
json.dump(out,open("fan_hough.json","w"))
