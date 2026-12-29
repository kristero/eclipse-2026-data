"""Eclipse geometry along the Arguedas-DHO38 great circle at 75 km altitude."""
import numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.iers_degraded_accuracy='warn'
from astropy.time import Time; from astropy.coordinates import EarthLocation,AltAz,get_body,get_sun; import astropy.units as u
def slerp(p,q,f):
    v=lambda x:np.array([np.cos(np.radians(x[0]))*np.cos(np.radians(x[1])),np.cos(np.radians(x[0]))*np.sin(np.radians(x[1])),np.sin(np.radians(x[0]))])
    a,b=v(p),v(q); w=np.arccos(a@b); c=(np.sin((1-f)*w)*a+np.sin(f*w)*b)/np.sin(w); return np.degrees(np.arcsin(c[2])),np.degrees(np.arctan2(c[1],c[0])),w*6371
RX=(42.2065,-1.5855); TX=(53.0789,7.6150)
t=Time('2026-08-12T17:20:00')+np.arange(0,130*2+1)*30*u.s
def obsc(lat,lon,h):
    loc=EarthLocation(lat=lat*u.deg,lon=lon*u.deg,height=h*u.km); fr=AltAz(obstime=t,location=loc)
    s=get_body('sun',t,loc).transform_to(fr); m=get_body('moon',t,loc).transform_to(fr)
    rs=np.degrees(np.arcsin(696000/s.distance.to_value(u.km))); rm=np.degrees(np.arcsin(1737.4/m.distance.to_value(u.km))); d=s.separation(m).deg
    A=np.zeros(len(t))
    for i in range(len(t)):
        r,R,x=rs[i],rm[i],d[i]
        if x>=r+R: continue
        if x<=abs(R-r): A[i]=min(1,(R/r)**2); continue
        a=np.arccos(np.clip((x*x+r*r-R*R)/(2*x*r),-1,1)); b=np.arccos(np.clip((x*x+R*R-r*r)/(2*x*R),-1,1))
        A[i]=(r*r*(a-np.sin(2*a)/2)+R*R*(b-np.sin(2*b)/2))/(np.pi*r*r)
    return A,s.alt.deg
hm=lambda i:t[i].iso[11:19]
print('path length %.0f km'%slerp(RX,TX,.5)[2])
rows=[]
for lab,f,h in [('Arguedas ground',0,.47),('0.0',0,75),('0.25',.25,75),('0.5',.5,75),('0.75',.75,75),('DHO38',1.,75)]:
    la,lo,_=slerp(RX,TX,f) if 0<f<1 else ((*RX,0) if f==0 else (*TX,0)); A,alt=obsc(la,lo,h); on=np.where(A>0)[0]; rows.append(A)
    g=lambda T:A[np.argmin(abs((t-Time('2026-08-12T'+T)).sec))]; b=lambda T:alt[np.argmin(abs((t-Time('2026-08-12T'+T)).sec))]
    print(f'{lab:16s} ({la:.2f},{lo:.2f}) start {hm(on[0])} max {A.max():.3f} at {hm(A.argmax())} end {hm(on[-1])} | obsc 17:33:30 {g("17:33:30"):.3f} 17:44 {g("17:44:00"):.3f} 18:08 {g("18:08:00"):.3f} 18:28 {g("18:29:00"):.3f} | Sun alt 17:33 {b("17:33:30"):.1f} 18:08 {b("18:08:00"):.1f} 18:29 {b("18:29:00"):.1f}')
np.savez('../out/geom.npz',t=t.unix,site=rows[0],mid=rows[3],mean=np.mean(rows[1:],0))
