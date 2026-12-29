"""Forward model of the wide-angle scattered light (aureole + instrument) and sky in the HDR mosaic.
I_obs = I_c + A*(K_alpha * I_c) + S(plane);  I_c = data - scatter - S where observed, C*(pB/p(r)+F_amp*F_BA(r)) in the saturated ring / inner corona (K-Cor pB), 0 on the Moon."""
import numpy as np, json, sys
from astropy.io import fits
from scipy import ndimage, optimize, signal
import solgeom as G, thomson as T
B=12                                     # canvas bin (output px)
RMAX=6.0
half=int(np.ceil(RMAX*G.RS/B)); N=2*half+1
jj,ii=np.meshgrid(np.arange(N),np.arange(N))
X=G.SUN[0]+(jj-half)*B; Y=G.SUN[1]+(ii-half)*B        # output-frame coordinates of canvas cells
dxs=X-G.SUN[0]; dys=Y-G.SUN[1]
r=np.hypot(dxs,dys)/G.RS; PA=(np.degrees(np.arctan2(-dxs,-dys))+G.THETA)%360
# data
Ho=np.load("hdr6_out_withmoon.npy")
good=np.isfinite(Ho)
Hs=ndimage.uniform_filter(np.where(good,Ho,0.0),B); Gs=ndimage.uniform_filter(good.astype(np.float32),B)
Ic=ndimage.map_coordinates(Hs,[Y,X],order=1,cval=0.0); fr=ndimage.map_coordinates(Gs,[Y,X],order=1,cval=0.0)
Iobs=np.where(fr>0.95,Ic/np.maximum(fr,1e-6),np.nan)
# footprint (inside any video frame): cells where the output grid exists and not NaN due to saturation? use footprint file
foot_out=G.hdr_canvas_to_output(np.load("../ser/hdr6_footprint.npy").astype(np.float32),order=0,cval=0.0)>0.5
inside=ndimage.map_coordinates(foot_out.astype(np.float32),[Y,X],order=0,cval=0.0)>0.5
# Moon (v200 epoch, the level the HDR is tied to)
MOON200=(1399.86,2288.64); RMOON=G.RMOON_PX
rmoon=np.hypot(X-MOON200[0],Y-MOON200[1])/RMOON
moon=rmoon<1.0
# K-Cor pB on the canvas
k=fits.open("ext/kcor_20260812_182932_l2_pb_avg.fts.gz")[0]; K=k.data.astype(float); hk=k.header
ckx,cky=hk['CRPIX1']-1,hk['CRPIX2']-1; Rk=hk['R_SUN']
P=np.radians(PA)
pB=ndimage.map_coordinates(np.nan_to_num(K),[cky+r*Rk*np.cos(P),ckx-r*Rk*np.sin(P)],order=1,cval=np.nan)
pB=np.where((r>=1.07)&(r<=2.0),pB,np.nan)
# inward extrapolation (r<1.07): per 5-deg PA sector power-law fit over 1.07-1.17
pa_b=(PA//5).astype(int)
kslope=np.zeros(72); p107=np.zeros(72)
for s in range(72):
    m=(pa_b==s)&(r>=1.07)&(r<1.17)&np.isfinite(pB)&(pB>0)
    if m.sum()<20: kslope[s]=10; p107[s]=np.nanmedian(pB[(pa_b==s)&(abs(r-1.08)<0.01)]); continue
    c=np.polyfit(np.log(r[m]),np.log(pB[m]),1); kslope[s]=-c[0]; p107[s]=np.exp(np.polyval(c,np.log(1.07)))
kslope=np.clip(ndimage.uniform_filter1d(kslope,3,mode='wrap'),4,20)
inner=(r>=1.0)&(r<1.07)
pB=np.where(inner,p107[pa_b]*(r/1.07)**(-kslope[pa_b]),pB)
# pB beyond 2.0 (only used where no data): azimuthal-mean power law from 1.6-2.0
m=(r>1.6)&(r<2.0)&np.isfinite(pB)&(pB>0); c=np.polyfit(np.log(r[m]),np.log(pB[m]),1)
pB_far=np.exp(np.polyval(c,np.log(np.maximum(r,1.0))))
# polarisation degree model p(r) and F corona shape
rg=np.linspace(1.0,RMAX,120); pp,tt=T.los(T.ne_BA,rg); p_of_r=np.interp(r,rg,pp/tt)
FBA=1e-6*0.0532*np.maximum(r,1.0)**-2.5
# kernel grid (in canvas cells), theta in arcsec
kk=np.arange(-(N-1),N)*B*G.SCALE
KX,KY=np.meshgrid(kk,kk); TH=np.hypot(KX,KY)
def kernel(alpha,thc):
    Kk=(TH**2+thc**2)**(-alpha/2.0); return Kk/Kk.sum()
def conv(img,Kk): return signal.fftconvolve(img,Kk,mode='same')
# data weights
valid=np.isfinite(Iobs)&inside
ringedge=ndimage.binary_dilation(~(valid|moon|~inside),iterations=2)   # cells next to saturated/no-data
fitmoon=moon&(rmoon<0.90)&np.isfinite(Iobs)
over=valid&~ringedge&(r>1.35)&(r<1.75)&np.isfinite(pB)&(pB>1.5e-8)
print("cells: moon",fitmoon.sum()," overlap",over.sum()," valid",valid.sum())
def build_Ic(Cc,Famp,scat,S,Idata_mode=True):
    model_in=Cc*(pB/np.maximum(p_of_r,0.05)+Famp*FBA)
    model_far=Cc*(pB_far/np.maximum(p_of_r,0.05)+Famp*FBA)
    Icm=np.where(np.isfinite(pB),model_in,model_far)
    Icd=np.where(valid,Iobs-scat-S,np.nan)
    Ic=np.where(valid&~ringedge,Icd,Icm)
    Ic=np.where(moon|(r<1.0),0.0,Ic)
    return np.nan_to_num(np.clip(Ic,0,None))
def sky(s0,sx,sy): return s0+sx*(dxs/G.RS)+sy*(dys/G.RS)
state=dict(scat=np.zeros_like(r),S=np.full_like(r,50.0))
def residuals(q,ret=False):
    la,alpha,thc,Cc,Famp,s0,sx,sy=q
    A=10**la; S=sky(s0,sx,sy); Kk=kernel(alpha,thc)
    Ic=build_Ic(Cc*1e9,Famp,state['scat'],S)
    scat=A*conv(Ic,Kk)
    res_moon=(Iobs-(scat+S))[fitmoon]
    res_over=(Iobs-(Cc*1e9*(pB/p_of_r+Famp*FBA)+scat+S))[over]
    if ret: return scat,S,Ic
    w1=1.0/np.sqrt(fitmoon.sum()); w2=1.0/np.sqrt(over.sum())
    return np.concatenate([res_moon*w1/5.0,res_over*w2/20.0])
q0=np.array([-1.3,2.3,60.0,4.5e-9*1e0,1.0,40.0,0.0,0.0])   # C in L/ms per B_sun (x1e9 inside)
q0[3]=4.5
lo=[-3.5,1.2,5.0,1.0,0.0,-100,-60,-60]; hi=[0.0,4.5,600.0,15.0,5.0,200,60,60]
for it in range(3):
    sol=optimize.least_squares(residuals,q0,bounds=(lo,hi),x_scale=[0.2,0.2,30,0.5,0.3,10,5,5],diff_step=1e-3,max_nfev=120)
    q0=sol.x; scat,S,Ic=residuals(q0,True); state['scat']=scat; state['S']=S
    rm_=(Iobs-(scat+S))[fitmoon]; ro_=(Iobs-(q0[3]*1e9*(pB/p_of_r+q0[4]*FBA)+scat+S))[over]
    print(f"iter {it}: A={10**q0[0]:.4f} alpha={q0[1]:.3f} thc={q0[2]:.1f}\" C={q0[3]:.3f} L/ms per 1e-9 Bsun  F_amp={q0[4]:.2f} sky s0={q0[5]:.1f} sx={q0[6]:.1f} sy={q0[7]:.1f} | moon rms {np.std(rm_):.2f} mean {np.mean(rm_):+.2f}; overlap rms {np.std(ro_):.1f} mean {np.mean(ro_):+.1f}",flush=True)
np.savez("straylight_model.npz",q=q0,scat=scat,S=S,Ic=Ic,Iobs=Iobs,r=r,PA=PA,X=X,Y=Y,pB=pB,valid=valid,moon=moon,inside=inside,B=B,half=half,p_of_r=p_of_r)
json.dump(dict(A=10**q0[0],alpha=q0[1],theta_c=q0[2],C_per_1e9=q0[3],F_amp=q0[4],s0=q0[5],sx=q0[6],sy=q0[7]),open("straylight_fit.json","w"),indent=1)
