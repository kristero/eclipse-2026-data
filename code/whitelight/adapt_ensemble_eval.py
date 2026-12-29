import numpy as np, json, glob, re
from scipy import ndimage
RR=np.arange(1.0,3.6,0.004); PA=np.arange(0,360,0.1); P,R=np.meshgrid(PA,RR)
X=-R*np.sin(np.radians(P)); Y=R*np.cos(np.radians(P))
def pf(fn):
    z=np.load(fn); xg=z['x']; Dm=z['delta_los']
    i=(Y-xg[0])/(xg[1]-xg[0]); j=(X-xg[0])/(xg[1]-xg[0])
    c2=np.where(np.isfinite(Dm),np.cos(2*np.radians(Dm)),0.0); s2=np.where(np.isfinite(Dm),np.sin(2*np.radians(Dm)),0.0)
    return 0.5*np.degrees(np.arctan2(ndimage.map_coordinates(s2,[i,j],order=1),ndimage.map_coordinates(c2,[i,j],order=1)))
def circmean(d,w):
    a=np.radians(d); return float(0.5*np.degrees(np.arctan2((w*np.sin(2*a)).sum(),(w*np.cos(2*a)).sum())))
sel=np.load("tilt_robust_mask_medium.npy"); C=np.load("orientP_medium.npz")['coh']
SECT={"NE":(20,70),"N":(330,30)}
def insect(a,b): return ((P>=a)&(P<b)) if a<b else ((P>=a)|(P<b))
out={}
for rss in ("2.5","3.0"):
    files=sorted(glob.glob(f"pfss_los_adapt*_rss{rss}.npz"))
    vals={}
    for fn in files:
        k=int(re.search(r"adapt(\d+)_",fn).group(1)); D=pf(fn)
        for s,(a,b) in SECT.items():
            for r0 in (2.05,2.15,2.25,2.35,2.45,2.55,2.65):
                m=sel&insect(a,b)&(R>=r0-0.05)&(R<r0+0.05)
                if m.sum()<500: continue
                vals.setdefault((s,r0),[]).append(circmean(D[m],C[m]))
    out[rss]={f"{s}_{r0}":dict(n=len(v),mean=float(np.mean(v)),std=float(np.std(v)),min=float(np.min(v)),max=float(np.max(v))) for (s,r0),v in vals.items()}
    print("Rss",rss,"realisations",len(files)); [print("  ",k,{kk:round(vv,1) for kk,vv in v.items() if kk!='n'}) for k,v in out[rss].items()]
json.dump(out,open("adapt_ensemble_eval.json","w"),indent=1)
