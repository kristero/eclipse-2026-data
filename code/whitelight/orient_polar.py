"""Non-radiality of fine structure measured in polar coordinates (seam-robust): azimuthal+radial high-pass, structure tensor with physical metric."""
import numpy as np, json, sys
from scipy import ndimage
import solgeom as G
DPA=0.1; DR=0.004
def polar_logI(img,valid):
    PA=np.arange(0,360,DPA); RR=np.arange(1.0,3.6,DR)
    V=G.to_polar(np.where(valid,img,np.nan),PA,RR)
    return PA,RR,np.log(np.where(V>0,V,np.nan))
def nconv2(a,m,s):
    num=ndimage.gaussian_filter(np.where(m,a,0.0),s,mode=('nearest','wrap')); den=ndimage.gaussian_filter(m.astype(float),s,mode=('nearest','wrap'))
    return np.where(den>0.3,num/np.maximum(den,1e-6),np.nan)
def analyse(PA,RR,L,hp_pa_deg=8.0,hp_r=0.15,sd=(1.0,1.0),si_deg=1.2,si_r=0.04):
    m=np.isfinite(L)
    # high-pass: remove structure smooth over hp_pa_deg in PA and over hp_r in r
    base=nconv2(L,m,(0.01,hp_pa_deg/DPA/2.355))   # smooth along PA only: removes azimuthally extended structure (seams, envelopes)
    H=np.where(m,L-base,np.nan); mh=np.isfinite(H)
    Hs=nconv2(np.nan_to_num(H),mh,sd)
    Hs=np.where(mh,Hs,0.0)
    gr,gp=np.gradient(Hs)                # per pixel along r (axis0) and PA (axis1)
    rpx=RR[:,None]*G.RS                  # px per radian along PA at radius r
    gs=gp/(np.radians(DPA)*rpx)          # d/ds (per output px)
    grr=gr/(DR*G.RS)                     # d/dr (per output px)
    si=(si_r/DR,si_deg/DPA)
    Jss=nconv2(gs*gs,mh,si); Jrr=nconv2(grr*grr,mh,si); Jsr=nconv2(gs*grr,mh,si)
    tr=Jss+Jrr; det=Jss*Jrr-Jsr**2; q=np.sqrt(np.maximum(tr*tr/4-det,0)); coh=(2*q/(tr+1e-30))**2
    # dominant gradient direction angle in (s,r) plane; structure direction perpendicular
    phig=0.5*np.arctan2(2*Jsr,Jss-Jrr)          # angle from s-axis toward r-axis
    ts=-np.sin(phig); tr_=np.cos(phig)            # structure direction (s,r) components
    sgn=np.where(tr_<0,-1.0,1.0)
    delta=np.degrees(np.arctan2(ts*sgn,tr_*sgn))  # + : tilted toward increasing PA outward
    ok=mh&np.isfinite(delta)&np.isfinite(coh)
    return np.where(ok,delta,np.nan),np.where(ok,coh,np.nan),np.where(ok,tr,np.nan)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="test":
        PA=np.arange(0,360,DPA); RR=np.arange(1.0,3.6,DR); P,R=np.meshgrid(np.radians(PA),RR)
        for tilt in (0.0,10.0,-20.0):
            L=-4*np.log(R)+0.05*np.cos(120*(P-np.tan(np.radians(tilt))*np.log(R)))+0.03*np.sin(2*np.pi*R/0.05)   # rays + concentric ripples
            d,c,_=analyse(PA,RR,L); sel=(R>1.3)&(R<3.2)
            print(f"synthetic tilt {tilt:+.0f}: median delta {np.nanmedian(d[sel]):+.2f}, median coh {np.nanmedian(c[sel]):.2f}")
        sys.exit()
    Ho=np.load("hdr6_out_withmoon.npy")
    r,pa=G.pixel_polar(Ho.shape)
    mx,my,mr=G.MOON
    yy,xx=np.mgrid[0:Ho.shape[0],0:Ho.shape[1]]
    moon=np.hypot(xx-mx,yy-my)<1.02*mr
    valid=np.isfinite(Ho)&(Ho>0)&~moon&(r>1.0)
    valid&=~ndimage.binary_dilation(~valid,iterations=10)
    # frame edges of each video (straight seams) masked
    seam=np.zeros_like(valid)
    for k in ("v200","v100","v50"):
        w=G.hdr_canvas_to_output(np.load(f"../ser/hdr6_w_{k}.npy"),order=1,cval=0.0); fp=w>0
        seam|=ndimage.binary_dilation(fp^ndimage.binary_erosion(fp,iterations=1),iterations=20)
    valid&=~seam
    PA,RR,L=polar_logI(Ho,valid)
    out={}
    for tag,kw in {"fine":dict(hp_pa_deg=4.0,si_deg=0.8,si_r=0.03),"medium":dict(hp_pa_deg=8.0,si_deg=1.5,si_r=0.05),"coarse":dict(hp_pa_deg=15.0,si_deg=3.0,si_r=0.08)}.items():
        d,c,e=analyse(PA,RR,L,**kw)
        np.savez(f"orientP_{tag}.npz",PA=PA,RR=RR,delta=d.astype(np.float32),coh=c.astype(np.float32),energy=e.astype(np.float32))
        rows=[]
        for a in np.arange(1.2,3.4,0.1):
            sel=(RR>=a)&(RR<a+0.1); dd=d[sel]; cc=c[sel]; mm=np.isfinite(dd)&(cc>0.3)
            if mm.sum()<3000: rows.append([float(a),None,None,None,int(mm.sum())]); continue
            x=np.abs(dd[mm]); w=cc[mm]; o=np.argsort(x); cw=np.cumsum(w[o]); med=float(x[o][np.searchsorted(cw,0.5*cw[-1])])
            rows.append([float(a),med,float(np.average(dd[mm],weights=w)),float(w[x<5].sum()/w.sum()),int(mm.sum())])
        out[tag]=rows
        print(tag,[(round(x[0],1),None if x[1] is None else round(x[1],1),None if x[2] is None else round(x[2],1)) for x in rows],flush=True)
    json.dump(out,open("orientP_summary.json","w"),indent=1)
