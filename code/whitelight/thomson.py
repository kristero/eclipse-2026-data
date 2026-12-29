"""Thomson scattering (van de Hulst 1950 / Billings 1966) line-of-sight integrals for pB and total B of the K corona."""
import numpy as np
_trapz=getattr(np,"trapezoid",None) or np.trapz
RSUN_CM=6.957e10
SIG=np.pi*6.6524587e-25/2.0*1.0      # pi*sigma_e/2 with sigma_e the (differential normalisation) Thomson cross-section / (8pi/3) * ... see note
# Note: Billings (1966) use sigma_e = 7.95e-26 cm^2 (differential cross-section r_e^2); pi*sigma_e/2 = 1.249e-25 cm^2
SIG=np.pi*7.94e-26/2.0
def vdh(r):
    s=np.clip(1.0/r,0,1-1e-12); c=np.sqrt(1-s*s); L=np.log((1+s)/c)
    A=c*s*s
    B=-(1/8.)*(1-3*s*s-(c*c/s)*(1+3*s*s)*L)
    C=4/3.-c-(c**3)/3.
    D=(1/8.)*(5+s*s-(c*c/s)*(5-s*s)*L)
    return A,B,C,D
def los(ne_func,rho,u=0.6,zmax=30.0,nz=4000):
    """pB and tB (in units of mean solar brightness B_sun) at impact parameters rho (R_sun) for n_e(r) [cm^-3]."""
    rho=np.atleast_1d(rho).astype(float)
    z=np.concatenate([np.linspace(0,2,nz//2,endpoint=False),np.geomspace(2,zmax,nz//2)])
    out_p=[];out_t=[]
    for p in rho:
        r=np.sqrt(p*p+z*z); A,B,C,D=vdh(r); ne=ne_func(r); s2=(p/r)**2
        fp=ne*s2*((1-u)*A+u*B); ft=ne*(2*((1-u)*C+u*D)-s2*((1-u)*A+u*B))
        k=2*_trapz(fp,z)*RSUN_CM; t=2*_trapz(ft,z)*RSUN_CM
        out_p.append(k); out_t.append(t)
    norm=SIG/(1-u/3.)
    return norm*np.array(out_p),norm*np.array(out_t)
def ne_BA(r): return 1e8*(0.036*r**-1.5+1.55*r**-6+2.99*r**-16)
def ne_saito_eq(r): return 1e8*(3.09*r**-16+1.58*r**-6+0.0251*r**-2.5)   # Saito (1970) equatorial
def ne_saito_pol(r): return 1e8*(3.09*r**-16*(1-0.5)+1.58*r**-6*(1-0.95)+0.0251*r**-2.5*(1-0.95**0.5))  # crude polar (phi=90)
if __name__=="__main__":
    rr=np.array([1.1,1.2,1.3,1.5,1.7,2.0,2.5,3.0,3.5])
    pB,tB=los(ne_BA,rr)
    BAK=1e-6*(1.425*rr**-7+2.565*rr**-17)
    for r,a,b,c in zip(rr,pB,tB,BAK):
        print(f"r={r:.2f}  pB={a:.3e}  tB={b:.3e}  p={a/b:.3f}   BA K-term {c:.3e}  tB/BA_K {b/c:.2f}")
