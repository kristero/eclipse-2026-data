import numpy as np, json
from astropy.io import fits
from scipy import ndimage
import base as B, solgeom as G
O=B.O; reg=json.load(open("stack_to_output.json"))
H=B.load_output(); r,pa=G.pixel_polar(H.shape)
def to_out(tag,exp):
    A=fits.getdata(O+f"per_video_stacks/stack_{tag}ms_linear.fits").astype(np.float32)/exp
    yy,xx=np.mgrid[0:H.shape[0],0:H.shape[1]].astype(np.float32)
    ok=np.isfinite(A)
    v=ndimage.map_coordinates(np.where(ok,A,0),[yy-reg[tag]['dy'],xx-reg[tag]['dx']],order=1,cval=0)
    m=ndimage.map_coordinates(ok.astype(np.float32),[yy-reg[tag]['dy'],xx-reg[tag]['dx']],order=1,cval=0)
    return np.where(m>0.999,v,np.nan)
S2=to_out("200",200.); S1=to_out("100",100.); S5=to_out("050",50.)
out={}
for name,(a,b) in {"200-100":(S2,S1),"100-050":(S1,S5),"200-050":(S2,S5)}.items():
    D=np.log(a)-np.log(b); ok=np.isfinite(D)
    ok&=ndimage.binary_erosion(ok,iterations=15)
    num=ndimage.gaussian_filter(np.where(ok,D,0),10); den=ndimage.gaussian_filter(ok.astype(float),10)
    Dh=np.where(ok&(den>0.5),D-num/np.maximum(den,1e-6),np.nan)
    rows=[]
    for r0 in np.arange(1.3,3.4,0.1):
        s=np.isfinite(Dh)&(r>=r0)&(r<r0+0.1)
        if s.sum()<2000: continue
        q=Dh[s]; sd=1.4826*np.median(np.abs(q-np.median(q)))
        rows.append((round(float(r0+0.05),2),float(sd),int(s.sum())))
    # autocorrelation width of the difference (in a clean box of the N region)
    s=np.isfinite(Dh)&(r>2.0)&(r<2.4)
    ys,xs=np.nonzero(s); y0,x0=int(np.median(ys)),int(np.median(xs))
    box=Dh[y0-100:y0+100,x0-100:x0+100]
    if np.isfinite(box).mean()>0.95:
        bb=np.nan_to_num(box-np.nanmean(box)); F=np.fft.fft2(bb); ac=np.real(np.fft.ifft2(F*np.conj(F))); ac=np.fft.fftshift(ac)/ac.max()
        c=ac[100,100:106]; acw=c.tolist()
    else: acw=None
    out[name]=dict(rows=rows,autocorr_x_0to5px=acw)
    print(name,"log-diff sigma by r:",[(a,round(b,4)) for a,b,_ in rows],"autocorr:",None if acw is None else np.round(acw,2))
json.dump(out,open("noise_stackdiff.json","w"),indent=1)
