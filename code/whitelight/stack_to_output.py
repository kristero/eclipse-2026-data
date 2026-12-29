"""Find the translation (and 90-deg rotation) that maps each per-video stack onto the delivered output frame."""
import numpy as np, json, warnings
from astropy.io import fits
from scipy import ndimage
warnings.filterwarnings("ignore")
O="DATA/whitelight/"
H=fits.getdata(O+"video_mosaic_HDR_linear.fits").astype(np.float32)
B=4
def prep(a,b=B):
    h,w=(a.shape[0]//b)*b,(a.shape[1]//b)*b; a=a[:h,:w].reshape(h//b,b,w//b,b)
    m=np.nanmean(a,axis=(1,3))
    ok=np.isfinite(m)&(m>0)
    L=np.log(np.where(ok,m,1.0))
    num=ndimage.gaussian_filter(np.where(ok,L,0),6); den=ndimage.gaussian_filter(ok.astype(float),6)
    hp=np.where(ok,L-num/np.maximum(den,1e-6),0)
    ok=ok&ndimage.binary_erosion(ok,iterations=12)
    hp=np.where(ok,hp,0); return hp,ok.astype(float)
Hh,Hm=prep(H)
res={}
for tag,exp in (("050",50.),("100",100.),("200",200.)):
    A=fits.getdata(O+f"per_video_stacks/stack_{tag}ms_linear.fits").astype(np.float32)/exp
    best=None
    for k in range(4):
        Ar=np.rot90(A,k)
        Ah,Am=prep(Ar)
        sh=(Hh.shape[0]+Ah.shape[0],Hh.shape[1]+Ah.shape[1])
        F=lambda x: np.fft.rfft2(x,sh)
        num=np.fft.irfft2(F(Hh*Hm)*np.conj(F(Ah*Am)),sh)
        s1=np.fft.irfft2(F(Hh**2*Hm)*np.conj(F(Am)),sh); s2=np.fft.irfft2(F(Hm)*np.conj(F(Ah**2*Am)),sh)
        ov=np.fft.irfft2(F(Hm)*np.conj(F(Am)),sh)
        c=np.where(ov>0.4*Am.sum(),num/np.sqrt(np.maximum(s1*s2,1e-12)),0)
        i,j=np.unravel_index(np.argmax(c),c.shape)
        ty=i if i<sh[0]//2 else i-sh[0]; tx=j if j<sh[1]//2 else j-sh[1]
        print(tag,"rot90 k=",k,"ncc",round(float(c[i,j]),3),"shift (x,y) px",tx*B,ty*B,"overlap frac",round(float(ov[i,j]/Am.sum()),2),flush=True)
        if best is None or c[i,j]>best[0]: best=(float(c[i,j]),int(k),int(tx*B),int(ty*B))
    res[tag]=dict(ncc=best[0],rot90=best[1],dx=best[2],dy=best[3])
json.dump(res,open("stack_to_output_coarse.json","w"),indent=1); print(res)
