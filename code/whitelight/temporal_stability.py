"""Change of the corona between exposures 14-29 s apart: smoothed log-difference of independent per-video stacks vs pure-noise expectation."""
import numpy as np, json
from astropy.io import fits
from scipy import ndimage
import base as B, solgeom as G
O=B.O; reg=json.load(open("stack_to_output.json")); H=B.load_output(); r,_=G.pixel_polar(H.shape)
def to_out(tag,exp):
    A=fits.getdata(O+f"per_video_stacks/stack_{tag}ms_linear.fits").astype(np.float32)/exp
    yy,xx=np.mgrid[0:H.shape[0],0:H.shape[1]].astype(np.float32); ok=np.isfinite(A)
    v=ndimage.map_coordinates(np.where(ok,A,0),[yy-reg[tag]['dy'],xx-reg[tag]['dx']],order=1,cval=0); m=ndimage.map_coordinates(ok.astype(np.float32),[yy-reg[tag]['dy'],xx-reg[tag]['dx']],order=1,cval=0)
    return np.where(m>0.999,v,np.nan)
S2=to_out("200",200.); S1=to_out("100",100.); S5=to_out("050",50.)
mid={"200":"18:29:04 UT","100":"18:29:19 UT","050":"18:29:33 UT"}
rng=np.random.default_rng(3); out={}
for name,(a,b,dt) in {"200-100 ms":(S2,S1,15.0),"100-50 ms":(S1,S5,13.6),"200-50 ms":(S2,S5,28.5)}.items():
    D=np.log(a)-np.log(b); ok=np.isfinite(D)&ndimage.binary_erosion(np.isfinite(D),iterations=15)
    num=ndimage.gaussian_filter(np.where(ok,D,0),10); den=ndimage.gaussian_filter(ok.astype(float),10); Dh=np.where(ok&(den>0.5),D-num/np.maximum(den,1e-6),np.nan)
    rows={}
    for sm in (3,6):
        m=np.isfinite(Dh); Ds=ndimage.gaussian_filter(np.where(m,Dh,0),sm)/np.maximum(ndimage.gaussian_filter(m.astype(float),sm),1e-6)
        sel=m&(r>1.9)&(r<2.6)&ndimage.binary_erosion(m,iterations=3*sm)
        sig=1.4826*np.median(np.abs(Dh[sel]-np.median(Dh[sel])))
        wn=ndimage.gaussian_filter(rng.normal(0,1,(600,600)),0.89); wn*=sig/wn.std(); wns=ndimage.gaussian_filter(wn,sm)
        obs=1.4826*np.median(np.abs(Ds[sel]-np.median(Ds[sel]))); exp_=wns[50:-50,50:-50].std()
        rows[f"smooth_{sm}px"]=dict(obs_sigma_percent=float(obs*100),noise_only_sigma_percent=float(exp_*100),ratio=float(obs/exp_),scale_arcsec=float(2.355*sm*1.262))
    out[name]=dict(dt_s=dt,pixel_sigma_percent=float(sig*100),**rows)
    print(name,out[name])
json.dump(out,open("temporal_stability.json","w"),indent=1)
