"""Adopted geometry of the video mosaic (output frame of the delivered products) and polar/solar-frame resampling helpers."""
import numpy as np, json, os
from astropy.io import fits
from scipy import ndimage
O="DATA/whitelight/"
SER_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","ser")
RSUN_AS=947.07          # apparent solar radius at 18:29 UT (K-Cor header 947.04; DE440 topocentric 947.07)
RMOON_AS=979.2          # topocentric lunar radius (IAU k=0.2725076), Spain, 18:29 UT (site-dependent at the 0.1% level)
RMOON_PX=776.0          # Moon limb radius in the 50 ms frames (limb fits of frames 56-120: 775-778 px)
SCALE=RMOON_AS/RMOON_PX # arcsec/px
RS=RSUN_AS/SCALE        # solar radius in px
THETA=16.7              # deg: solar PA = image angle (from image-up toward image-left) + THETA; image not mirrored
SUN=(1403.9,2263.4)     # Sun centre in the output frame (x,y), from C3 direction + lunar ephemeris motion
MOON=(1387.2873464870606,2280.427846917443,775.0660068794997)
P_ANGLE=15.187; B0=6.509; L0=224.595; CAR_ROT=2314   # K-Cor header, 18:29:32 UT
def load_hdr(which="hdr6"):
    if which=="hdr6":
        h=fits.open(O+"video_mosaic_HDR_linear.fits")[0]; return h.data.astype(np.float32)
    raise ValueError(which)
def pixel_polar(shape,sun=SUN,rs=RS,theta=THETA):
    yy,xx=np.mgrid[0:shape[0],0:shape[1]].astype(np.float32)
    dx=xx-sun[0]; dy=yy-sun[1]
    r=np.hypot(dx,dy)/rs; pa=(np.degrees(np.arctan2(-dx,-dy))+theta)%360
    return r,pa
def to_polar(img,pa_grid,r_grid,sun=SUN,rs=RS,theta=THETA,order=1,valid=None):
    """sample img on a (len(r_grid),len(pa_grid)) polar grid; NaN outside data."""
    P,R=np.meshgrid(np.radians(np.asarray(pa_grid)-theta),np.asarray(r_grid))
    x=sun[0]-R*rs*np.sin(P); y=sun[1]-R*rs*np.cos(P)
    good=np.isfinite(img) if valid is None else valid
    a=np.where(good,img,0.0)
    v=ndimage.map_coordinates(a,[y,x],order=order,mode='constant',cval=0.0)
    m=ndimage.map_coordinates(good.astype(np.float32),[y,x],order=1,mode='constant',cval=0.0)
    return np.where(m>0.999,v,np.nan).astype(np.float32)
def to_solar_frame(img,half_size_rs=3.8,sun=SUN,rs=RS,theta=THETA,order=1,step=1.0):
    """resample to a solar-north-up, east-left frame centred on the Sun (FITS-style display with origin lower)."""
    n=int(np.ceil(half_size_rs*rs/step)); g=np.arange(-n,n+1)*step
    X,Y=np.meshgrid(g,g)            # X: +west (right), Y: +north (up) in arcsec-like px units
    E=-X; N=Y
    # sky (E,N) -> image (left,up): rotate by -theta
    c,s=np.cos(np.radians(theta)),np.sin(np.radians(theta))
    left=c*E - s*N ; up=s*E + c*N
    # check: PA of image-up vector should be theta. image-up (left=0,up=1): E= s*... (verified numerically in verify_geometry)
    x=sun[0]-left; y=sun[1]-up
    good=np.isfinite(img)
    v=ndimage.map_coordinates(np.where(good,img,0.0),[y,x],order=order,mode='constant',cval=0.0)
    m=ndimage.map_coordinates(good.astype(np.float32),[y,x],order=1,mode='constant',cval=0.0)
    return np.where(m>0.999,v,np.nan).astype(np.float32), n
def verify_geometry():
    # a point displaced 'up' in the image must have PA = theta; a point 'left' PA = theta+90
    shape=(4000,3000)
    for (dx,dy,expect) in ((0,-100,THETA),(-100,0,THETA+90),(100,0,THETA-90)):
        x=SUN[0]+dx; y=SUN[1]+dy
        pa=(np.degrees(np.arctan2(-(x-SUN[0]),-(y-SUN[1])))+THETA)%360
        print("pixel offset",(dx,dy),"PA",round(pa,2),"expected",expect%360)
    # to_solar_frame: north (Y>0) must map to PA 0
    c,s=np.cos(np.radians(THETA)),np.sin(np.radians(THETA))
    E,N=0.0,1.0; left=c*E-s*N; up=s*E+c*N
    x=SUN[0]-left*100; y=SUN[1]-up*100
    print("solar north unit -> image offset",(round(x-SUN[0],2),round(y-SUN[1],2)),"-> PA",round((np.degrees(np.arctan2(-(x-SUN[0]),-(y-SUN[1])))+THETA)%360,3))
    E,N=1.0,0.0; left=c*E-s*N; up=s*E+c*N; x=SUN[0]-left*100; y=SUN[1]-up*100
    print("solar east unit -> PA",round((np.degrees(np.arctan2(-(x-SUN[0]),-(y-SUN[1])))+THETA)%360,3))
if __name__=="__main__":
    print(f"scale {SCALE:.4f}\"/px  R_sun {RS:.1f} px  Sun centre {SUN}  theta {THETA}")
    verify_geometry()
def hdr_canvas_to_output(A,order=1,cval=np.nan):
    """warp an array on the HDR merge canvas (ser/hdr*_*.npy) onto the delivered output grid (2798x3563)."""
    cr=json.load(open(os.path.join(SER_DIR,"crossreg_v200.json"))); meta=json.load(open(os.path.join(SER_DIR,"hdr6_meta.json")))
    lf50=json.load(open(os.path.join(SER_DIR,"moon_hdr.json")))["v50"]['limbfit_median']; off=meta['ref_offset']
    ch=(lf50[0]-cr['v50']['dx']+off[0], lf50[1]-cr['v50']['dy']+off[1])
    yy,xx=np.mgrid[0:3563,0:2798].astype(np.float32)
    u=ch[0]-(yy-MOON[1]); v=ch[1]+(xx-MOON[0])
    good=np.isfinite(A)
    out=ndimage.map_coordinates(np.where(good,A,0.0).astype(np.float32),[v,u],order=order,mode='constant',cval=0.0)
    m=ndimage.map_coordinates(good.astype(np.float32),[v,u],order=1,mode='constant',cval=0.0)
    return np.where(m>0.999,out,cval).astype(np.float32)
