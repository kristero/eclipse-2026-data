"""The NE non-radial ray, traced along its own ridge: per-exposure amplitude/FWHM, profile of every instrument across the ridge, tilt vs r."""
import numpy as np, json
from PIL import Image
from scipy import ndimage, optimize
from astropy.io import fits
import solgeom as G, bgmodel as BG
import kmparams as KP
DPA=0.05; PA=np.arange(15,60,DPA)
Ho=np.load("hdr6_out_withmoon.npy"); r_,pa_=G.pixel_polar(Ho.shape); mx,my,mr=G.MOON
yy,xx=np.mgrid[0:Ho.shape[0],0:Ho.shape[1]]
valid=np.isfinite(Ho)&(Ho>0)&(np.hypot(xx-mx,yy-my)>1.02*mr)&(r_>1.0); valid&=~ndimage.binary_dilation(~valid,iterations=8)
LO=np.where(valid,np.log(np.where(valid,Ho,1)),np.nan)
RRt=np.arange(1.70,3.02,0.02); O=G.to_polar(LO,PA,RRt)
def hp_pa(M,w):
    ok=np.isfinite(M); num=ndimage.gaussian_filter1d(np.where(ok,M,0.0),w/DPA/2.355,axis=1); den=ndimage.gaussian_filter1d(ok.astype(float),w/DPA/2.355,axis=1)
    return np.where(ok&(den>0.5),M-num/np.maximum(den,1e-6),np.nan)
H=hp_pa(ndimage.gaussian_filter1d(np.nan_to_num(O),0.6/DPA,axis=1),14.0); H=np.where(np.isfinite(O),H,np.nan)
# continuity tracking starting at r=2.0 (PA from the earlier trace)
pa_start=35.16     # ridge position angle at 2.0 R_sun (first trace of the mosaic)
i0=int(np.argmin(abs(RRt-2.0))); trace=np.full(len(RRt),np.nan); trace[i0]=pa_start
for direction in (+1,-1):
    prev=pa_start
    for i in range(i0+direction,len(RRt) if direction>0 else -1,direction):
        row=H[i]; sel=np.abs(PA-prev)<=1.5
        if np.isfinite(row[sel]).sum()<20: break
        j=np.nanargmax(np.where(sel,row,np.nan)); trace[i]=PA[j]; prev=0.7*prev+0.3*PA[j]
ok=np.isfinite(trace); print("ridge traced for r =",RRt[ok].min(),"-",RRt[ok].max())
# smooth the trace (running median then polynomial) for tilt
rr=RRt[ok]; tt=trace[ok]; tt=ndimage.median_filter(tt,5,mode='nearest'); c=np.polyfit(rr,tt,3); ridge=lambda r: np.polyval(c,r)
print("ridge PA(r):",[(round(x,1),round(float(ridge(x)),2)) for x in (1.8,2.0,2.2,2.4,2.6,2.8,3.0)])
def tilt(r):
    d=(ridge(r+0.01)-ridge(r-0.01))/0.02; return np.degrees(np.arctan(r*np.radians(d)))
print("tilt(r):",[(x,round(float(tilt(x)),1)) for x in (1.8,2.0,2.2,2.4,2.6,2.8,3.0)])
# per-exposure amplitude
rates={k:G.hdr_canvas_to_output(np.load(f"../ser/hdr6_R_{k}_raw.npy")) for k in ("v200","v100","v50")}
RRa=np.arange(1.75,3.0,0.05); pol={k:G.to_polar(v,PA,RRa) for k,v in rates.items()}; polH=G.to_polar(Ho,PA,RRa)
def gfit(x,y):
    okk=np.isfinite(y)
    if okk.sum()<40: return (np.nan,)*4
    f=lambda p: p[0]*np.exp(-0.5*((x[okk]-p[1])/p[2])**2)+p[3]+p[4]*(x[okk]-x[okk].mean())-y[okk]
    p0=[max(np.nanmax(y[okk])-np.nanmedian(y[okk]),1e-3),x[okk][np.nanargmax(y[okk])],1.5,np.nanmedian(y[okk]),0.0]
    try:
        r=optimize.least_squares(f,p0,bounds=([0,x[okk].min(),0.4,-np.inf,-np.inf],[np.inf,x[okk].max(),5.0,np.inf,np.inf]))
        J=r.jac; cov=np.linalg.pinv(J.T@J)*np.sum(r.fun**2)/(okk.sum()-5); return r.x[0],r.x[1],r.x[2]*2.355,np.sqrt(cov[0,0])
    except Exception: return (np.nan,)*4
amp={}
for name,P in (("v50",pol["v50"]),("v100",pol["v100"]),("v200",pol["v200"]),("mosaic",polH)):
    L=[]
    for i,r in enumerate(RRa):
        c0=ridge(r); sel=np.abs(PA-c0)<=8.0; a,mu,fw,e=gfit(PA[sel],P[i][sel]); L.append((float(r),a,mu-c0,fw,e))
    amp[name]=L
print("r | amplitude (L/ms) per exposure 50/100/200 | mosaic FWHM(deg)")
for i,r in enumerate(RRa):
    print(f"{r:4.2f} | "+" ".join(f"{amp[k][i][1]:5.1f}" for k in ('v50','v100','v200'))+f" | {amp['mosaic'][i][3]:4.1f}  (centre offset {amp['mosaic'][i][2]:+.2f})")
# cross profiles for four data sets, aligned on the ridge
dP=np.arange(-9,9.01,0.1)
def aligned_profile(getter,r0,r1,step=0.02):
    acc=[]
    for r in np.arange(r0,r1+1e-9,step):
        acc.append(getter(r,ridge(r)+dP))
    return np.nanmean(np.array(acc),axis=0)
# ours: log hdr hp
def ours_g(r,pa): 
    v=G.to_polar(LO,pa%360,np.array([r]))[0]; return v
def hp1(p,w=6.0):
    ok=np.isfinite(p); num=ndimage.gaussian_filter1d(np.where(ok,p,0.0),w/0.1/2.355); den=ndimage.gaussian_filter1d(ok.astype(float),w/0.1/2.355); return np.where(ok&(den>0.5),p-num/np.maximum(den,1e-6),np.nan)
Aimg=np.array(Image.open("km/km_belbimbre.webp").convert("L")).astype(float)
def km_g(r,pa):
    x,y=KP.solar_to_px(pa,r); return np.log(ndimage.map_coordinates(Aimg,[y,x],order=1)+5)
k=fits.open("ext/kcor_20260812_182932_l2_pb_avg.fts.gz")[0]; K=k.data.astype(float); hk=k.header; ckx,cky,Rk=hk['CRPIX1']-1,hk['CRPIX2']-1,hk['R_SUN']
Kl=ndimage.gaussian_filter(np.log10(np.clip(np.nan_to_num(K),1e-10,None)),1.2)
def kcor_g(r,pa): P=np.radians(pa); return ndimage.map_coordinates(Kl,[cky+r*Rk*np.cos(P),ckx-r*Rk*np.sin(P)],order=1)
C2=np.array(Image.open("ext/lasco_c2_20260812_182433.jp2")).astype(float); angc=np.radians(-176.292)
def c2_g(r,pa):
    P=np.radians(pa); X=-r*947.06*np.sin(P); Y=r*947.06*np.cos(P); Xd=np.cos(angc)*X-np.sin(angc)*Y; Yd=np.sin(angc)*X+np.cos(angc)*Y
    return np.log(np.maximum(ndimage.map_coordinates(C2,[1023-(506.5+Yd/11.9),510.2+Xd/11.9],order=1),1))
profiles={}
for name,getter,bands in (("this work",ours_g,((1.8,2.0),(2.2,2.4),(2.6,2.85))),("Belbimbre",km_g,((1.8,2.0),(2.2,2.4))),("K-Cor",kcor_g,((1.45,1.6),(1.6,1.75))),("LASCO C2",c2_g,((2.45,2.7),(2.7,3.0)))):
    for (a,b) in bands:
        p=aligned_profile(getter,a,b); h=hp1(p); s=np.nanstd(h[np.abs(dP)>4]) ; core=np.abs(dP)<=1.2; edge=(np.abs(dP)>3)&(np.abs(dP)<7)
        cval=np.nanmean(h[core])-np.nanmean(h[edge]); profiles[f"{name}|{a}-{b}"]=dict(dP=dP.tolist(),h=[None if not np.isfinite(v) else float(v) for v in h],contrast_over_noise=float(cval/(s/np.sqrt(np.sum(core)/3.0))) if s>0 else None,core_minus_edge=float(cval),noise=float(s))
        print(f"{name:10s} r {a}-{b}: core-minus-edge {cval:+.4f} (side rms {s:.4f}); ratio {cval/s:+.2f} sigma_side")
json.dump(dict(ridge_coef=c.tolist(),ridge_r=[float(RRt[ok].min()),float(RRt[ok].max())],trace=[[float(a),float(b)] for a,b in zip(RRt[ok],trace[ok])],amp=amp,profiles=profiles),open("ne_ridge_final.json","w"),default=lambda v: None if not np.isfinite(v) else float(v))
