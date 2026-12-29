"""PFSS extrapolation (GONG zero-corrected synoptic map 2026-08-12 18:14 UT) and plane-of-sky products for the eclipse view."""
import numpy as np, warnings, json; warnings.filterwarnings("ignore")
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
import sunpy.map
from sunpy.coordinates import frames, get_earth, sun
from sunkit_magex import pfss
from sunkit_magex.pfss import tracing
RSS=float(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 2.5
gmap=sunpy.map.Map("ext/mrzqs260812t1814c2314_165.fits.gz")
gmap=gmap.resample([360,180]*u.pix)
t=Time("2026-08-12T18:29:20")
earth=get_earth(t)
print("B0",sun.B0(t).to(u.deg),"P",sun.P(t).to(u.deg),"L0",sun.L0(t).to(u.deg),"CR",sun.carrington_rotation_number(t))
pin=pfss.Input(gmap,40,RSS)
pout=pfss.pfss(pin)
# ---- source-surface neutral line (HCS) in Carrington coords
ss_br=pout.source_surface_br
np.save(f"pfss_ssbr_rss{RSS}.npy",ss_br.data)
# ---- field lines seeded near the limb in the plane of sky: seeds on a grid of (r=1.02) over all Stonyhurst lon/lat, keep those near the limb (|lon| 60-120 deg)
lats=np.radians(np.arange(-88,89,2.0)); lons=np.radians(np.r_[np.arange(-135,-44,3.0),np.arange(45,136,3.0)])
LA,LO=np.meshgrid(lats,lons)
seeds=SkyCoord(LO.ravel()*u.rad,LA.ravel()*u.rad,1.02*const_rsun if False else 1.02*696000*u.km,frame=frames.HeliographicStonyhurst,obstime=t,observer=earth)
seeds=seeds.transform_to(frames.HeliographicCarrington(obstime=t,observer=earth))
tracer=tracing.PerformanceTracer()
flines=tracer.trace(seeds,pout)
# project to the observer (helioprojective arcsec) and store polylines with polarity/open flag
out=[]
for fl in flines:
    c=fl.coords
    if len(c)<5: continue
    hp=c.transform_to(frames.Helioprojective(observer=earth,obstime=t))
    hs=c.transform_to(frames.HeliographicStonyhurst(obstime=t))
    xs=hp.Tx.to(u.arcsec).value; ys=hp.Ty.to(u.arcsec).value
    # heliocentric cartesian z (toward observer) to know front/back
    hcc=c.transform_to(frames.Heliocentric(observer=earth,obstime=t))
    zz=hcc.z.to(u.km).value/696000.0; rr=np.sqrt(hcc.x.to(u.km).value**2+hcc.y.to(u.km).value**2+hcc.z.to(u.km).value**2)/696000.0
    out.append(dict(x=xs.tolist(),y=ys.tolist(),z=zz.tolist(),r=rr.tolist(),open=bool(fl.is_open),pol=int(fl.polarity)))
json.dump(out,open(f"pfss_lines_rss{RSS}.json","w"))
print("traced",len(out),"lines; open",sum(o['open'] for o in out))
# ---- B field on plane-of-sky grid (heliocentric x,y with z=0): angle of the projected field to the local radial direction
xs=np.linspace(-4,4,161); X,Y=np.meshgrid(xs,xs); R=np.hypot(X,Y)
m=(R>1.03)&(R<RSS)
pts=SkyCoord(x=X[m]*696000*u.km,y=Y[m]*696000*u.km,z=np.zeros(m.sum())*u.km,frame=frames.Heliocentric(observer=earth,obstime=t))
car=pts.transform_to(pout.coordinate_frame)
Bv=pout.get_bvec(car,out_type="cartesian")
# get_bvec returns (Bx,By,Bz) in the Carrington cartesian frame -> rotate to heliocentric (observer) frame via direction transform
# easier: finite-difference the position mapping for the direction of B: step along B in Carrington cartesian and map back
from astropy.coordinates import CartesianRepresentation
cc=car.cartesian; B_=np.array(Bv).T if np.ndim(Bv)==2 else np.array(Bv)
Bn=B_/np.linalg.norm(B_,axis=1)[:,None]
step=0.01*696000
p2=CartesianRepresentation(cc.x+Bn[:,0]*step*u.km, cc.y+Bn[:,1]*step*u.km, cc.z+Bn[:,2]*step*u.km)
c2=SkyCoord(car.frame.realize_frame(p2)).transform_to(frames.Heliocentric(observer=earth,obstime=t))
dxp=(c2.x-pts.x).to(u.km).value; dyp=(c2.y-pts.y).to(u.km).value
ang_field=np.degrees(np.arctan2(dyp,dxp)); ang_rad=np.degrees(np.arctan2(Y[m],X[m]))
dlt=(ang_field-ang_rad+90)%180-90
D=np.full(X.shape,np.nan); D[m]=dlt
np.savez(f"pfss_pos_angle_rss{RSS}.npz",x=xs,delta=D,Bmag=np.full(X.shape,np.nan))
print("plane-of-sky |delta| median by r:",[ (round(a,1),round(float(np.nanmedian(np.abs(D[(R>=a)&(R<a+0.25)]))),1)) for a in np.arange(1.05,RSS,0.25)])
