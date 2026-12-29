"""Scattered light with the kernel SHAPE fixed from the C3 difference frames (broken power law), fitting amplitude, sky, C, F_amp."""
import numpy as np, json, sys
from scipy import ndimage, optimize, signal
exec(open("straylight_fit.py").read().split("def sky(")[0])
A1=float(sys.argv[1]); TB=float(sys.argv[2]); A2=float(sys.argv[3]); TAG=sys.argv[4]
THMIN=30.0
far=valid&(r>2.9)
Kk=np.where(TH>=THMIN,np.where(TH<TB,np.maximum(TH,THMIN)**(-A1),TB**(-A1)*(TH/TB)**(-A2)),0.0); Kk/=Kk.sum()
state=dict(scat_unit=None)
def unit_scat(Cc,Famp,scat_prev,S_prev):
    Ic=build_Ic(Cc*1e9,Famp,scat_prev,S_prev); return conv(Ic,Kk),Ic
scat=np.zeros_like(r); S0=40.0; q=np.array([0.4,3.0,1.0,40.0])
for it in range(5):
    lA,Cc,Famp,S0g=q
    us,Ic=unit_scat(Cc,Famp,scat,S0)
    def resid(p):
        lA,Cc,Famp,S0=p; sc=(10**lA)*us
        r1=(Iobs-(sc+S0))[fitmoon]/5.0
        r2=(Iobs-(Cc*1e9*(pB/p_of_r+Famp*FBA)+sc+S0))[over]/30.0
        fr=(Iobs-(sc+S0))[far]; r3=np.minimum(fr-5.0,0.0)/3.0
        return np.concatenate([r1/np.sqrt(fitmoon.sum()),r2/np.sqrt(over.sum()),3*r3/np.sqrt(far.sum())])
    sol=optimize.least_squares(resid,q,bounds=([-3,0.5,0.0,0.0],[0.5,10.0,4.0,150.0]),x_scale=[0.1,0.3,0.3,5])
    q=sol.x; scat=(10**q[0])*us; S0=q[3]
    r1=(Iobs-(scat+S0))[fitmoon]; r2=(Iobs-(q[1]*1e9*(pB/p_of_r+q[2]*FBA)+scat+S0))[over]; fr=(Iobs-(scat+S0))[far]
    print(f"{TAG} iter {it}: A={10**q[0]:.3f} C={q[1]:.2f}/1e-9Bsun F_amp={q[2]:.2f} sky={q[3]:.1f} | moon rms {np.std(r1):.1f} (mean {np.mean(r1):+.1f}); overlap rms {np.std(r2):.1f} (mean {np.mean(r2):+.1f}); far resid median {np.median(fr):.1f} p5 {np.percentile(fr,5):.1f}",flush=True)
np.savez(f"straylight_model4_{TAG}.npz",q=q,scat=scat,S=S0,Ic=Ic,Iobs=Iobs,r=r,PA=PA,X=X,Y=Y,pB=pB,valid=valid,moon=moon,inside=inside,B=B,half=half,p_of_r=p_of_r)
json.dump(dict(alpha1=A1,theta_break=TB,alpha2=A2,A=float(10**q[0]),C_per_1e9=float(q[1]),F_amp=float(q[2]),sky=float(q[3])),open(f"straylight_fit4_{TAG}.json","w"),indent=1)
