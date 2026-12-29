import numpy as np, sys
sys.path.insert(0,"../ser")
from scipy import ndimage
from structure2 import build_structure
import solgeom as G
Ho=np.load("hdr6_out_withmoon.npy")
r,pa=G.pixel_polar(Ho.shape)
mx,my,mr=G.MOON
yy,xx=np.mgrid[0:Ho.shape[0],0:Ho.shape[1]]
moon=np.hypot(xx-mx,yy-my)<1.0*mr
valid=np.isfinite(Ho)&(Ho>0)&~moon&(r>1.0)
logI=np.log10(np.where(valid,Ho,1.0)).astype(np.float32)
N,info=build_structure(logI,valid,r.astype(np.float32))
# radius-dependent display smoothing as in the delivered products (0.7 px at 1.5 R -> 2.5 px at 3 R)
Ns=N.copy()
for s,(a,b) in ((0.7,(0,1.7)),(1.3,(1.7,2.2)),(1.9,(2.2,2.7)),(2.5,(2.7,9))):
    num=ndimage.gaussian_filter(np.where(valid,N,0.0),s); den=ndimage.gaussian_filter(valid.astype(np.float32),s)
    sm=np.where(den>0.3,num/np.maximum(den,1e-6),np.nan); sel=(r>=a)&(r<b); Ns[sel]=sm[sel]
Ns[~valid]=np.nan
np.save("struct_N_hdr6.npy",Ns.astype(np.float32)); print(info)
