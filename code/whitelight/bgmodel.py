"""Access to the fitted scattered-light + sky background (canvas) on arbitrary output-frame coordinates / polar grids."""
import numpy as np, json
from scipy import ndimage
import solgeom as G
def load(tag="nominal"):
    d=np.load(f"straylight_model4_{tag}.npz"); fit=json.load(open(f"straylight_fit4_{tag}.json"))
    bg=d['scat']+float(d['S']); B=int(d['B']); half=int(d['half'])
    return bg,B,half,fit
def sample(bg,B,half,x,y):
    j=(np.asarray(x)-G.SUN[0])/B+half; i=(np.asarray(y)-G.SUN[1])/B+half
    return ndimage.map_coordinates(bg,[i,j],order=3,mode='nearest')
def polar(bg,B,half,PA,RR):
    P,R=np.meshgrid(np.radians(np.asarray(PA)-G.THETA),np.asarray(RR))
    x=G.SUN[0]-R*G.RS*np.sin(P); y=G.SUN[1]-R*G.RS*np.cos(P)
    return sample(bg,B,half,x,y)
