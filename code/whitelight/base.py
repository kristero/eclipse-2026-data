"""Common data access for the eclipse-only analysis (rebuilt 2026-09-29 from the delivered FITS products)."""
import numpy as np, json, os, warnings
from astropy.io import fits
from scipy import ndimage
import solgeom as G
warnings.filterwarnings("ignore", category=RuntimeWarning)
O="DATA/whitelight/"
PK=O+"AandA_analysis/fits/"
NAMES={"rate":"rate","bg":"background_model","B":"brightness_Bsun","struct":"structure"}
_HERE=os.path.dirname(os.path.abspath(__file__))
# calibration consistent with the corrected (mean-brightness) F corona, 2026-10-02 (calibration_corrF.json); falls back to the original
_CF=os.path.join(_HERE,"calibration_corrF.json") if os.path.exists(os.path.join(_HERE,"calibration_corrF.json")) else os.path.join(_HERE,"calibration.json")
C_CAL=json.load(open(_CF))['C_median']*1e9  # L/ms per B_sun
def load_solar(kind):
    h=fits.open(PK+f"eclipse_2026-08-12_{NAMES[kind]}_solarN.fits.fz")[1]
    return h.data.astype(np.float32), h.header
def solar_centre(hdr): return hdr['CRPIX1']-1.0, hdr['CRPIX2']-1.0, hdr['R_SUN']
def polar_solar(A,hdr,PA,RR,order=1):
    """sample a solar-frame array (N up = +row, E = -column) on a (len(RR),len(PA)) grid; NaN outside valid data."""
    cx,cy,rs=solar_centre(hdr)
    P,R=np.meshgrid(np.radians(np.asarray(PA)),np.asarray(RR))
    j=cx-R*rs*np.sin(P); i=cy+R*rs*np.cos(P)
    good=np.isfinite(A)
    v=ndimage.map_coordinates(np.where(good,A,0.0),[i,j],order=order,mode='constant',cval=0.0)
    m=ndimage.map_coordinates(good.astype(np.float32),[i,j],order=1,mode='constant',cval=0.0)
    return np.where(m>0.999,v,np.nan).astype(np.float32)
def solar_pixel_polar(hdr,shape):
    cx,cy,rs=solar_centre(hdr)
    yy,xx=np.mgrid[0:shape[0],0:shape[1]].astype(np.float32)
    X=xx-cx; Y=yy-cy
    return np.hypot(X,Y)/rs, np.degrees(np.arctan2(-X,Y))%360
# ---------------- output frame (delivered mosaic orientation) ----------------
def load_output():
    return fits.getdata(O+"video_mosaic_HDR_linear.fits").astype(np.float32)
def footprints(shape):
    """per-video frame footprints (framecount>0) mapped onto the output frame (translation from stack_to_output.json)."""
    reg=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"stack_to_output.json")))
    out={}
    for tag in ("050","100","200"):
        fc=fits.getdata(O+f"per_video_stacks/stack_{tag}ms_framecount.fits").astype(np.float32)
        yy,xx=np.mgrid[0:shape[0],0:shape[1]].astype(np.float32)
        v=ndimage.map_coordinates(fc,[yy-reg[tag]['dy'],xx-reg[tag]['dx']],order=0,mode='constant',cval=0.0)
        out[tag]=v
    return out
def output_valid(H,moon_pad=1.02,erode=10,seam_px=20):
    r,pa=G.pixel_polar(H.shape)
    mx,my,mr=G.MOON
    yy,xx=np.mgrid[0:H.shape[0],0:H.shape[1]]
    moon=np.hypot(xx-mx,yy-my)<moon_pad*mr
    valid=np.isfinite(H)&(H>0)&~moon&(r>1.0)
    valid&=~ndimage.binary_dilation(~valid,iterations=erode)
    seam=np.zeros_like(valid)
    fp=footprints(H.shape)
    for k,v in fp.items():
        f=v>0
        seam|=ndimage.binary_dilation(f^ndimage.binary_erosion(f,iterations=1),iterations=seam_px)
    return valid&~seam, valid, seam, r, pa, fp
