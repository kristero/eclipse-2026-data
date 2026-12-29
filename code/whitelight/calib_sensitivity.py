"""How do n_e and T_H depend on the photometric calibration C (L/ms per B_sun)?
B = (rate - bg)/(f*C); K = B - F_Allen(mean-brightness units). f scans the calibration; 'noF' treats B as pure K."""
import numpy as np, json
import ne_atlas as NA, base as B
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); Pp=np.load("polar_hdr6.npy"); Pbg=np.load("polar_bg.npy")
SECT={"S coronal hole":(185,215),"SE streamer":(146,158),"NW streamer":(305,335),"W streamer":(255,285),"NE":(20,45),"N polar region":(345,15)}
def insect(a,b): return ((PA>=a)&(PA<b)) if a<b else ((PA>=a)|(PA<b))
def at(r,v,x): return float(np.interp(x,r,v)) if r.min()-1e-6<=x<=r.max()+1e-6 else None
F_LIST=[0.5,0.7,0.85,1.0,1.2,1.4,2.0]
out={}
for name,(a,b) in SECT.items():
    sm=insect(a,b); pa_c=((a+((b-a)%360)/2))%360
    prof_L=np.nanmean((Pp[:,sm]-Pbg[:,sm])*NA.CORR[:,sm],axis=1);  # brightness correction (1 if EXTCORR unset)
    cov=np.isfinite(Pp[:,sm]).mean(1); bgL=np.nanmean(Pbg[:,sm],axis=1)
    res={}
    for tag,f,useF in [(f"f{f}",f,True) for f in F_LIST]+[("noF",1.0,False)]:
        Bc=prof_L/(f*B.C_CAL); F=NA.F_corona(RR,pa_c) if useF else 0*RR
        K=Bc-F
        # fixed radial window per sector (from the nominal run) so that only C changes, not the fit range
        nom=json.load(open("sector_profiles.json"))[name]['nominal']
        ok=(RR>=nom['rmin'])&(RR<=nom['rmax'])&(cov>0.8)&np.isfinite(K)&(K>0)
        if ok.sum()<15 or ((K<=0)&(RR>=nom['rmin'])&(RR<=nom['rmax'])&(cov>0.8)).sum()>3: res[tag]=None; continue
        c,rms=NA.fit_profile(RR[ok][::2],K[ok][::2])
        rr=RR[ok]
        res[tag]=dict(Kfrac15=None if at(RR,K/Bc,1.5) is None else at(RR,K/Bc,1.5),Kfrac14=at(RR,K/Bc,1.4),
                      ne14=at(rr,NA.ne_of(c,rr),1.4),ne15=at(rr,NA.ne_of(c,rr),1.5),T14=at(rr,NA.T_of(c,rr),1.4),T15=at(rr,NA.T_of(c,rr),1.5),
                      rms=rms/np.log(10),nK=float(-np.polyfit(np.log(rr),np.log(K[ok]),1)[0]))
    out[name]=res
    rref='15' if res['f1.0'] and res['f1.0']['ne15'] else '14'
    print(f"\n{name}  (window {nom['rmin']:.2f}-{nom['rmax']:.2f}, values at 1.{rref[1]} R; K fraction at 1.{rref[1]}: {res['f1.0'][f'Kfrac{rref}']:.2f})")
    for tag,v in res.items():
        if v is None or v[f'ne{rref}'] is None or v[f'T{rref}'] is None: print(f"  {tag:6s}: K corona <= 0 (no solution)"); continue
        n0=res['f1.0'][f'ne{rref}']; T0=res['f1.0'][f'T{rref}']
        print(f"  {tag:6s}: n_e={v[f'ne{rref}']:.3g} ({v[f'ne{rref}']/n0:.2f}x nominal)  T_H={v[f'T{rref}']/1e6:.2f} MK ({v[f'T{rref}']/T0:.2f}x)  n_K={v['nK']:.1f}  Kfrac={v[f'Kfrac{rref}']:.2f}")
json.dump(out,open("calib_sensitivity.json","w"),indent=1)
