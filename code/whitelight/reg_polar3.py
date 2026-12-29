"""Rotation + Sun centre + scale from azimuthally high-passed polar maps (ours vs K-Cor)."""
import numpy as np, json
from astropy.io import fits
from scipy import ndimage, optimize
k=fits.open("ext/kcor_20260812_182932_l2_pb_avg.fts.gz")[0]; K=k.data.astype(float); hk=k.header
ckx,cky=hk['CRPIX1']-1,hk['CRPIX2']-1; Rk=hk['R_SUN']; sk=hk['CDELT1']; RSUN_AS=hk['RSUN_OBS']
O="DATA/whitelight/"
h=fits.open(O+"video_mosaic_HDR_linear.fits")[0]; I=h.data.astype(float); mx,my,mr=h.header['MOONX'],h.header['MOONY'],h.header['MOONR']
DPA=0.5; PA=np.arange(0,360,DPA); RR=np.arange(1.45,2.21,0.025)
P,Rg=np.meshgrid(np.radians(PA),RR)
Kv=ndimage.map_coordinates(K,[cky+Rg*Rk*np.cos(P),ckx-Rg*Rk*np.sin(P)],order=1,cval=np.nan)
Ii=np.where(np.isfinite(I)&(I>0),I,-1.0); Im=(np.isfinite(I)&(I>0)).astype(float)
Im_e=ndimage.binary_erosion(Im>0.5,iterations=5).astype(float)
def hp(L,w=30.0):
    out=np.full_like(L,np.nan); n=int(w/DPA); kk=np.ones(n)/n
    for i in range(L.shape[0]):
        v=L[i]; ok=np.isfinite(v)
        if ok.sum()<60: continue
        vv=np.where(ok,v,0.0); ww=ok.astype(float)
        num=np.convolve(np.r_[vv[-n:],vv,vv[:n]],kk,'same')[n:-n]; den=np.convolve(np.r_[ww[-n:],ww,ww[:n]],kk,'same')[n:-n]
        d=np.where(ok&(den>0.6),v-num/np.maximum(den,1e-6),np.nan); s=np.nanstd(d); out[i]=d/s
    return out
HK=hp(np.log10(np.where(Kv>2e-9,Kv,np.nan)))
def ours_polar(th,cx,cy,Rs):
    ph=P-np.radians(th)            # image angle for sky PA
    x=cx-Rg*Rs*np.sin(ph); y=cy-Rg*Rs*np.cos(ph)
    v=ndimage.map_coordinates(Ii,[y,x],order=1,cval=-1.0); m=ndimage.map_coordinates(Im_e,[y,x],order=0,cval=0.0)>0.5
    return np.where(m&(v>0),np.log10(np.maximum(v,1e-9)),np.nan)
def score(q,ret=False):
    th,cx,cy,Rs=q
    HO=hp(ours_polar(th,cx,cy,Rs))
    ok=np.isfinite(HO)&np.isfinite(HK)
    a=HO[ok]; b=HK[ok]; a=a-a.mean(); b=b-b.mean()
    c=float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
    return (c,int(ok.sum())) if ret else c
Rs0=RSUN_AS/1.262
best=None
for th in np.arange(15,20.01,0.5):
    for dx in np.arange(-10,41,10):
        for dy in np.arange(-40,21,10):
            c=score((th,mx+dx,my+dy,Rs0))
            if best is None or c>best[0]: best=(c,th,dx,dy)
print("grid best",best,flush=True)
c,th,dx,dy=best
f=lambda q:-score(q)
r=optimize.minimize(f,[th,mx+dx,my+dy,Rs0],method='Nelder-Mead',options=dict(xatol=0.01,fatol=1e-6,maxiter=600,initial_simplex=np.array([[th,mx+dx,my+dy,Rs0],[th+0.5,mx+dx,my+dy,Rs0],[th,mx+dx+5,my+dy,Rs0],[th,mx+dx,my+dy+5,Rs0],[th,mx+dx,my+dy,Rs0*1.01]])))
c,n=score(r.x,True); th,cx,cy,Rs=r.x
print(f"refined theta={th:.3f} centre ({cx:.2f},{cy:.2f}) = Moon+({cx-mx:+.2f},{cy-my:+.2f}) Rs={Rs:.2f}px -> scale {RSUN_AS/Rs:.4f}\"/px  NCC={c:.4f} n={n}",flush=True)
# profile scans for uncertainties (curvature of NCC)
out=dict(theta=th,sun_x=cx,sun_y=cy,Rs_px=Rs,scale=RSUN_AS/Rs,ncc=c,n=n,moon=[mx,my,mr])
for name,idx,step in (("theta",0,0.25),("cx",1,2.0),("cy",2,2.0),("Rs",3,3.0)):
    vals=[]
    for d in np.arange(-4,5)*step:
        q=r.x.copy(); q[idx]+=d; vals.append(score(q))
    vals=np.array(vals); d=np.arange(-4,5)*step
    pcoef=np.polyfit(d,vals,2); curv=-2*pcoef[0]
    print(f"  scan {name}: {np.round(vals,4)}  vertex offset {-pcoef[1]/(2*pcoef[0]):+.3f}",flush=True)
    out["scan_"+name]=vals.tolist()
json.dump(out,open("geom_polar.json","w"),indent=1)
