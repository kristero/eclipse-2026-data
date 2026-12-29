import numpy as np, json
from astropy.io import fits
from scipy import ndimage
import base as B, solgeom as G
PA=np.arange(0,360,0.25); RR=np.arange(1.0,3.8001,0.005)
rate,h=B.load_solar("rate"); bg,_=B.load_solar("bg"); Bs,_=B.load_solar("B")
Pp=B.polar_solar(rate,h,PA,RR); Pbg=B.polar_solar(bg,h,PA,RR); PB=B.polar_solar(Bs,h,PA,RR)
np.save("polar_hdr6.npy",Pp); np.save("polar_bg.npy",Pbg); np.save("polar_B.npy",PB); np.save("polar_pa.npy",PA); np.save("polar_r.npy",RR)
print("shapes",rate.shape,Pp.shape,"finite",np.isfinite(Pp).mean())
# check: brightness = (rate-bg)/C
chk=(Pp-Pbg)/B.C_CAL; m=np.isfinite(chk)&np.isfinite(PB)
print("B check median ratio",np.nanmedian(PB[m]/chk[m]))
# K-Cor pB polar (own centre and scale)
k=fits.open("ext/kcor_20260812_182932_l2_pb_avg.fts.gz")[0]; K=k.data.astype(float); hk=k.header
ckx,cky=hk['CRPIX1']-1,hk['CRPIX2']-1; Rk=hk['R_SUN']
P,R=np.meshgrid(np.radians(PA),RR)
Kp=ndimage.map_coordinates(np.nan_to_num(K,nan=0.0),[cky+R*Rk*np.cos(P),ckx-R*Rk*np.sin(P)],order=1,cval=np.nan)
Kp[(R*Rk>505)]=np.nan
np.save("polar_kcor_pb.npy",Kp.astype(np.float32))
# coverage summary: first unsaturated radius per 10-deg sector and outer limit
rows=[]
for a in range(0,360,10):
    sel=(PA>=a)&(PA<a+10)
    fin=np.isfinite(Pp[:,sel]).mean(1)
    ok=RR[fin>0.5]
    rows.append((a,float(ok.min()) if ok.size else None,float(ok.max()) if ok.size else None))
print("coverage (PA0, rmin, rmax):",[(a,None if b is None else round(b,2),None if c is None else round(c,2)) for a,b,c in rows])
json.dump(rows,open("coverage_sectors.json","w"))
# quick sanity: sector brightness at 1.6 R
i=np.argmin(abs(RR-1.6))
for a,b in ((185,215),(305,335),(345,375),(20,45),(146,158)):
    sel=((PA>=a)&(PA<b)) if b<=360 else ((PA>=a)|(PA<b-360))
    print("PA",a,b,"B(1.6)",np.nanmean(PB[i,sel]))
