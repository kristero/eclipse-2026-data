"""Physical parameters of the NE non-radial ray: electron-density excess for a Gaussian cross-section in the plane of the sky,
contrast against the ambient POS-inversion density, mass per unit length."""
import numpy as np, json
import thomson as T, base as B, ne_atlas as NA
d=json.load(open("ne_ridge_final.json")); atlas=json.load(open("ne_atlas.json"))['nominal']
RS=6.957e10; MP=1.6726e-24
def ambient_c(pa=35.0):
    rows=[x for x in atlas if x['ok'] and abs(((x['pa']-pa+180)%360)-180)<=3]
    return np.median(np.array([x['coef'] for x in rows]),axis=0)
c_amb=ambient_c(35.0)
def dB_gauss(rho,sig,dn0,u=0.6,nz=4001):
    """excess total brightness (B_sun) of a Gaussian tube (sigma in R_sun, peak dn0) centred in the POS at impact rho"""
    z=np.linspace(-6*sig,6*sig,nz); r=np.sqrt(rho**2+z**2); A,Bv,C,D=T.vdh(r); s2=(rho/r)**2
    ft=2*((1-u)*C+u*D)-s2*((1-u)*A+u*Bv)
    ne=dn0*np.exp(-0.5*(z/sig)**2)
    return T.SIG/(1-u/3.)*np.trapz(ne*ft,z)*RS
out=[]
for r,amp,_,fwhm,err in [row for row in d['amp']['v100'] if row[0] in (1.8,1.9,2.0,2.1,2.2,2.3,2.4)] if 'v100' in d['amp'] else []:
    pass
rows=[]
for key in ("v200","v100","v50"):
    for row in d['amp'].get(key,[]):
        rows.append((key,)+tuple(row))
res=[]
for rr in (1.8,1.9,2.0,2.1,2.2,2.3,2.4):
    vals=[x for x in rows if abs(x[1]-rr)<1e-6 and np.isfinite(x[2]) and np.isfinite(x[4])]
    if not vals: continue
    amp=np.median([x[2] for x in vals]); fwhm=np.median([x[4] for x in vals])
    dB=amp/B.C_CAL*float(NA.CORR[np.argmin(abs(NA.RR-rr)),np.argmin(abs(NA.PA-35.0))])  # brightness correction (1 if EXTCORR unset)
    sig=np.radians(fwhm)*rr/2.355
    unit=dB_gauss(rr,sig,1.0)
    dn0=dB/unit
    n_amb=float(NA.ne_of(c_amb,np.array([rr]))[0])
    Kamb=float(np.interp(rr,NA.RHO,np.stack([NA.KER[i] for i in range(len(NA.EXPS))],0).T@c_amb)) if False else None
    mpl=1.2*MP*dn0*2*np.pi*(sig*RS)**2   # g per cm of length
    res.append(dict(r=rr,amp_Lms=float(amp),dB_Bsun=float(dB),fwhm_deg=float(fwhm),fwhm_Mm=float(np.radians(fwhm)*rr*RS/1e8),dn0=float(dn0),n_ambient=n_amb,contrast=float((dn0+n_amb)/n_amb),mass_per_Rsun_g=float(mpl*RS),n_exposures=len(vals)))
    print(res[-1])
json.dump(res,open("ne_ray_phys.json","w"),indent=1)
