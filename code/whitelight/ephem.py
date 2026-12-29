import numpy as np, warnings; warnings.filterwarnings("ignore")
from astropy.time import Time
from astropy.coordinates import EarthLocation, get_body, solar_system_ephemeris, AltAz, GCRS
import astropy.units as u
from astropy.utils import iers
solar_system_ephemeris.set('de440s')
R_SUN_KM=696000.0; K_MOON=0.2725076*6378.137  # IAU lunar radius (km) used for eclipse predictions
sites={"Oviedo":(43.36,-5.85,230),"Leon":(42.60,-5.57,840),"Burgos":(42.34,-3.70,860),"Valladolid":(41.65,-4.72,700),"Zaragoza":(41.65,-0.88,200),"Teruel":(40.34,-1.11,915),"Valencia":(39.47,-0.38,15),"Palma":(39.57,2.65,20),"Soria":(41.77,-2.47,1060),"Bilbao":(43.26,-2.93,20)}
t=Time("2026-08-12 18:22:00",scale="utc")+np.arange(0,900,0.5)*u.s
def pa(c1,c2):
    # position angle of c2 relative to c1 (from north through east)
    return c1.position_angle(c2).deg
for name,(lat,lon,hgt) in sites.items():
    loc=EarthLocation(lat=lat*u.deg,lon=lon*u.deg,height=hgt*u.m)
    sun=get_body('sun',t,loc); moon=get_body('moon',t,loc)
    sep=sun.separation(moon).arcsec
    ds=sun.distance.to(u.km).value; dm=moon.distance.to(u.km).value
    rs=np.degrees(np.arcsin(R_SUN_KM/ds))*3600; rm=np.degrees(np.arcsin(K_MOON/dm))*3600
    tot=sep<(rm-rs)
    if not tot.any():
        i=np.argmin(sep-(rm-rs)); print(f"{name:10s}: no totality; min margin {(sep-(rm-rs))[i]:.1f}\""); continue
    i2=np.argmax(tot); i3=len(tot)-1-np.argmax(tot[::-1]); i3=min(i3,len(t)-3); i2=max(i2,2)
    im=np.argmin(sep)
    pa3=pa(moon[i3],sun[i3])   # C3 point = direction from Moon centre toward Sun centre
    pa2=pa(moon[i2],sun[i2])+180
    # relative motion PA of the Moon wrt Sun near C3
    dra=(moon[i3+2].ra-sun[i3+2].ra)-(moon[i3-2].ra-sun[i3-2].ra); ddec=(moon[i3+2].dec-sun[i3+2].dec)-(moon[i3-2].dec-sun[i3-2].dec)
    vpa=np.degrees(np.arctan2(dra.to(u.arcsec).value*np.cos(sun[i3].dec.rad),ddec.to(u.arcsec).value))%360
    vrate=np.hypot(dra.to(u.arcsec).value*np.cos(sun[i3].dec.rad),ddec.to(u.arcsec).value)/2.0
    aa=sun[i3].transform_to(AltAz(obstime=t[i3],location=loc))
    # parallactic angle q: angle between celestial north and zenith directions at the Sun
    ha=(t[i3].sidereal_time('apparent',longitude=lon*u.deg)-sun[i3].ra).rad; dec=sun[i3].dec.rad; ph=np.radians(lat)
    q=np.degrees(np.arctan2(np.sin(ha),np.tan(ph)*np.cos(dec)-np.sin(dec)*np.cos(ha)))
    print(f"{name:10s}: C2 {t[i2].strftime('%H:%M:%S.%f')[:-5]} C3 {t[i3].strftime('%H:%M:%S.%f')[:-5]} dur {(i3-i2)*0.5:5.1f}s  min sep {sep[im]:5.1f}\" (limit {rm[im]-rs[im]:.1f}\")  rm {rm[i3]:.2f}\" rs {rs[i3]:.2f}\" ratio {rm[i3]/rs[i3]:.4f}  C3 PA(cel) {pa3:6.1f}  C2 PA {pa2%360:6.1f}  Moon rel-motion PA {vpa:6.1f} rate {vrate:.3f}\"/s  Sun alt {aa.alt.deg:5.2f} az {aa.az.deg:6.2f} q {q:6.1f}")
