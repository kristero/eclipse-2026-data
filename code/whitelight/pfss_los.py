"""PFSS (GONG 18:14 UT, sunkit-magex) projected field direction: plane-of-sky and Thomson/LOS-weighted, plus HCS geometry and polar fields."""
import numpy as np, warnings, json, sys, time; warnings.filterwarnings("ignore")
import astropy.units as u
from astropy.coordinates import SkyCoord, CartesianRepresentation
from astropy.time import Time
import sunpy.map
from sunpy.coordinates import frames, get_earth
from sunkit_magex import pfss
import thomson as T
t0=time.time()
RSS=float(sys.argv[1]) if len(sys.argv)>1 else 2.5
t=Time("2026-08-12T18:29:20"); earth=get_earth(t)
# The GONG zqs map has CRVAL1 = 345 (first column at Carrington lon 165.5). sunkit-magex Output.get_bvec ignores the map's
# longitude offset, which displaced every get_bvec quantity by 165 deg. Regrid the map onto a standard lon-0 CEA grid first.
from sunkit_magex.pfss import utils as PU
from scipy import ndimage
_graw=sunpy.map.Map("ext/mrzqs260812t1814c2314_165.fits.gz")
_NX,_NY=360,180; _LO,_LA=np.meshgrid(np.arange(_NX)+0.5,np.degrees(np.arcsin((np.arange(_NY)-89.5)/90.0)))
_c=SkyCoord(_LO.ravel()*u.deg,_LA.ravel()*u.deg,frame=_graw.coordinate_frame); _px,_py=_graw.wcs.world_to_pixel(_c); _nx=_graw.data.shape[1]
_A=np.concatenate([_graw.data[:,-2:],_graw.data,_graw.data[:,:2]],axis=1).astype(float)
_G=ndimage.map_coordinates(_A,[np.asarray(_py),(np.asarray(_px)%_nx)+2],order=1,mode="nearest").reshape(_NY,_NX)
gmap=sunpy.map.Map(_G,PU.carr_cea_wcs_header(t.datetime,(_NX,_NY),map_center_longitude=180*u.deg)); gmap.meta["bunit"]="G"
pout=pfss.pfss(pfss.Input(gmap,40,RSS))
RSKM=695700.0
xs=np.linspace(-3.4,3.4,137); X,Y=np.meshgrid(xs,xs); RHO=np.hypot(X,Y)
m=(RHO>1.02)&(RHO<3.45)
ZS=np.array([-2.0,-1.4,-1.0,-0.7,-0.45,-0.25,-0.1,0.0,0.1,0.25,0.45,0.7,1.0,1.4,2.0])
def proj_dir(z):
    """projected (sky-plane) field direction angle relative to local radial, and projected fraction, for LOS depth z (R_sun, + toward observer)"""
    pts=SkyCoord(x=X[m]*RSKM*u.km,y=Y[m]*RSKM*u.km,z=np.full(m.sum(),z)*RSKM*u.km,frame=frames.Heliocentric(observer=earth,obstime=t))
    car=pts.transform_to(pout.coordinate_frame)
    rr=car.radius.to(u.km).value/RSKM
    inside=(rr>1.0)&(rr<RSS*0.999)
    dl=np.full(m.sum(),np.nan); fr=np.full(m.sum(),np.nan)
    # outside the source surface: field radial -> projected direction = radial of the 3D position: sky-plane radial, tilt 0, fraction rho/r
    rho=RHO[m]; fr[~inside]=rho[~inside]/np.maximum(rr[~inside],1e-6); dl[~inside]=0.0
    if inside.any():
        c=car[inside]
        B=pout.get_bvec(c,out_type="cartesian"); B=np.array(B.to_value(u.G) if hasattr(B,'to_value') else B)
        if B.shape[0]==3 and B.shape[1]!=3: B=B.T
        Bn=B/np.linalg.norm(B,axis=1)[:,None]
        cc=c.cartesian; step=0.004*RSKM
        p2=CartesianRepresentation(cc.x+Bn[:,0]*step*u.km, cc.y+Bn[:,1]*step*u.km, cc.z+Bn[:,2]*step*u.km)
        c2=SkyCoord(c.frame.realize_frame(p2)).transform_to(frames.Heliocentric(observer=earth,obstime=t))
        p0=pts[inside]
        dx=(c2.x-p0.x).to(u.km).value; dy=(c2.y-p0.y).to(u.km).value; dz=(c2.z-p0.z).to(u.km).value
        af=np.degrees(np.arctan2(dy,dx)); ar=np.degrees(np.arctan2(p0.y.to(u.km).value,p0.x.to(u.km).value))
        dl[inside]=(af-ar+90)%180-90
        fr[inside]=np.hypot(dx,dy)/np.sqrt(dx*dx+dy*dy+dz*dz)
    return dl,fr,rr
num_c=np.zeros(m.sum()); num_s=np.zeros(m.sum()); wsum=np.zeros(m.sum()); D0=None
for z in ZS:
    dl,fr,rr=proj_dir(z)
    if z==0.0: D0=dl.copy()
    rho=RHO[m]
    # Thomson total-brightness weight ~ n_e(r) * [2(1-u)C+...] ~ n_e(r)*(rho/r)^2 is adequate for a relative weight; use BA density
    w=T.ne_BA(rr)*(rho/rr)**2*np.where(np.isfinite(dl),fr**2,0.0)
    ang=np.radians(np.nan_to_num(dl))
    num_c+=w*np.cos(2*ang); num_s+=w*np.sin(2*ang); wsum+=w
    print(f"z={z:+.2f} done t={time.time()-t0:.0f}s",flush=True)
Dlos=0.5*np.degrees(np.arctan2(num_s,num_c)); coh=np.hypot(num_c,num_s)/np.maximum(wsum,1e-30)
DL=np.full(X.shape,np.nan); DL[m]=Dlos; DP=np.full(X.shape,np.nan); DP[m]=D0; CO=np.full(X.shape,np.nan); CO[m]=coh
np.savez(f"pfss_los_rss{RSS}.npz",x=xs,delta_los=DL,delta_pos=DP,coh=CO)
# also the legacy plane-of-sky file used by the earlier scripts
np.savez(f"pfss_pos_rss{RSS}.npz",x=xs,delta=np.where(RHO<RSS,DP,np.nan),B=np.full(X.shape,np.nan))
# HCS: source-surface Br; neutral line; max latitude; limb crossings
lon=np.linspace(0,360,361); lat=np.linspace(-89,89,179); LO,LA=np.meshgrid(lon,lat)
c=SkyCoord(LO*u.deg,LA*u.deg,RSS*RSKM*u.km,frame=pout.coordinate_frame)
Bss=pout.get_bvec(c.flatten(),out_type="spherical"); Bss=np.array(Bss.to_value(u.G) if hasattr(Bss,'to_value') else Bss)
if Bss.shape[0]==3 and Bss.shape[1]!=3: Bss=Bss.T
Br=Bss[:,0].reshape(LO.shape)
hs=c.transform_to(frames.HeliographicStonyhurst(obstime=t)); hp=c.transform_to(frames.Helioprojective(observer=earth,obstime=t))
sgn=np.sign(Br); nl_lat=[]
for j in range(len(lon)):
    col=sgn[:,j]; k=np.nonzero(col[1:]!=col[:-1])[0]
    nl_lat.append([float(0.5*(lat[i]+lat[i+1])) for i in k])
maxlat=max(abs(x) for l in nl_lat for x in l) if any(nl_lat) else None
pts=[]
for i,j in zip(*np.nonzero(sgn[:,1:]!=sgn[:,:-1])):
    sl=hs.lon.wrap_at(180*u.deg).deg[i,j]
    if 70<abs(sl)<110:
        x_,y_=hp.Tx.to(u.arcsec).value[i,j],hp.Ty.to(u.arcsec).value[i,j]
        pts.append((float(sl),float(hs.lat.deg[i,j]),float((np.degrees(np.arctan2(-x_,y_)))%360)))
# open-field fraction / polar field from the photospheric map
br0=gmap.data; latg=np.linspace(-89.5,89.5,br0.shape[0])
sinlat=np.sin(np.radians(latg))
def capmean(a,b):
    s=(latg>=a)&(latg<=b); return float(np.nanmean(br0[s,:]))
res=dict(rss=RSS,hcs_max_lat=maxlat,hcs_limb=pts,nl_lat_by_carlon={f"{lon[j]:.0f}":nl_lat[j] for j in range(0,361,10)},
         Br_mean_lat_gt60_N=capmean(60,90),Br_mean_lat_gt60_S=capmean(-90,-60),Br_mean_lat_gt70_N=capmean(70,90),Br_mean_lat_gt70_S=capmean(-90,-70),
         ss_open_flux_signed=float(np.nansum(Br*np.cos(np.radians(LA)))), time_s=time.time()-t0)
np.savez(f"pfss_ss_rss{RSS}.npz",lon=lon,lat=lat,Br=Br,stony_lon=hs.lon.wrap_at(180*u.deg).deg,stony_lat=hs.lat.deg,Tx=hp.Tx.to(u.arcsec).value,Ty=hp.Ty.to(u.arcsec).value)
json.dump(res,open(f"pfss_los_rss{RSS}.json","w"),indent=1)
print("done",RSS,"HCS max lat",maxlat,"limb crossings",sorted(set((round(a),round(b),round(c)) for a,b,c in pts)),"polar Br N/S (>60)",res['Br_mean_lat_gt60_N'],res['Br_mean_lat_gt60_S'],flush=True)
