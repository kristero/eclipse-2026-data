"""Fig. A.5: the north-east ray traced along its ridge."""
import numpy as np, json
from scipy import ndimage
import solgeom as G, figstyle as FS
import matplotlib.pyplot as plt
FS.setup()
R=json.load(open("ne_ridge_final.json")); kr=json.load(open("km/km_ne_ridge.json"))
c=np.array(R['ridge_coef']); ridge=lambda r: np.polyval(c,r)
def tilt(pa_of_r,r): d=(pa_of_r(r+0.01)-pa_of_r(r-0.01))/0.02; return np.degrees(np.arctan(r*np.radians(d)))
fig,ax=plt.subplots(2,2,figsize=(FS.COL2,FS.COL2*0.72)); ax=ax.ravel()
# (a) image
import base as B
St,hS=B.load_solar("struct"); cxs,cys,rss=B.solar_centre(hS); SC=2.0; x0,x1,y0,y1=-2.3,0.5,0.7,3.3   # solar-frame structure map (delivered FITS)
xs=np.arange(x0,x1,SC/G.RSUN_AS); ys=np.arange(y0,y1,SC/G.RSUN_AS); X,Y=np.meshgrid(xs,ys)
good=np.isfinite(St); img=ndimage.map_coordinates(np.where(good,St,0),[cys+Y*rss,cxs+X*rss],order=1); mm=ndimage.map_coordinates(good.astype(np.float32),[cys+Y*rss,cxs+X*rss],order=1)>0.99
v1,v2=np.nanpercentile(St,[1.5,99.5])
a=ax[0]; a.imshow(np.where(mm,img,np.nan),origin='lower',extent=[x0,x1,y0,y1],cmap='gray',vmin=v1,vmax=v2)
_T=np.array(R['trace']); _k=(_T[:,0]>=1.8)&(_T[:,0]<=2.85); rr=_T[_k,0]; pa=np.radians(ndimage.uniform_filter1d(ndimage.median_filter(_T[:,1],5,mode='nearest'),5)[_k]); a.plot(-rr*np.sin(pa),rr*np.cos(pa),color='#ff5050',lw=0.8,ls='--',label='traced ridge')
def xy(pp,r): t=np.radians(pp); return -r*np.sin(t),r*np.cos(t)
for pp in (0,20,40,60):
    t=np.radians(pp); a.plot([-1.0*np.sin(t),-3.4*np.sin(t)],[np.cos(t),3.4*np.cos(t)],color='w',lw=0.3,ls=':'); a.text(-3.15*np.sin(t),3.15*np.cos(t),f"{pp}°",color='w',fontsize=6,ha='center')
a.set_xlim(x0,x1); a.set_ylim(y0,y1); a.set_aspect('equal'); a.set_facecolor('k'); a.set_xlabel(r"X ($R_\odot$)"); a.set_ylabel(r"Y ($R_\odot$)"); a.legend(fontsize=5.5,loc='lower right'); a.set_title("(a) ridge in the mosaic (structure map)",fontsize=6.5)
# (b) amplitude per exposure
a=ax[1]; col={'v50':'tab:green','v100':'tab:orange','v200':'tab:blue'}; lab={'v50':'50 ms','v100':'100 ms','v200':'200 ms'}
for k in ('v200','v100','v50'):
    L=np.array([[np.nan if v is None else v for v in row] for row in R['amp'][k]]); m=(L[:,0]>=1.95)&(L[:,0]<=2.6)&(L[:,1]>1.0)
    a.semilogy(L[m,0],L[m,1],'o-',ms=2.5,lw=0.8,color=col[k],label=lab[k])
a.set_xlabel(r"$r$ ($R_\odot$) along the ridge"); a.set_ylabel("ridge excess (counts per ms)"); a.legend(fontsize=5.5)
a.set_title(r"(b) similar in all exposures up to 2.3 $R_\odot$",fontsize=6.5)
L=np.array([[np.nan if v is None else v for v in row] for row in R['amp']['mosaic']]); i=np.argmin(abs(L[:,0]-2.0)); j=np.argmin(abs(L[:,0]-2.3))
a.text(0.97,0.95,f"mosaic: {L[i,1]:.1f} counts/ms, FWHM {L[i,3]:.1f}° at 2.0 R$_\\odot$\n{L[j,1]:.1f} counts/ms, FWHM {L[j,3]:.1f}° at 2.3 R$_\\odot$\n(≈{L[i,1]/B.C_CAL/1e-9*float(np.load('polar_extcorr.npy')[np.argmin(abs(np.load('polar_r.npy')-2.0)),np.argmin(abs(np.load('polar_pa.npy')-35.0))]):.1f}$\\times10^{{-9}}$ B$_\\odot$ at 2.0 R$_\\odot$)",transform=a.transAxes,ha='right',va='top',fontsize=5.5)
# (c) profiles across the ridge
a=ax[2]; keys=[("this work|1.8-2.0",'k'),("this work|2.2-2.4",'0.35'),("this work|2.6-2.85",'0.6'),("Belbimbre|1.8-2.0",'#c09000'),("Belbimbre|2.2-2.4",'#805000'),("K-Cor|1.6-1.75",'b'),("LASCO C2|2.45-2.7",'#c00040')]
off=0
for kk,cc in keys:
    p=R['profiles'][kk]; dP=np.array(p['dP']); h=np.array([np.nan if v is None else v for v in p['h']]); z=h/p['noise']
    a.plot(dP,z-off*4.0,color=cc,lw=0.9); a.text(9.2,-off*4.0,f"{kk.replace('|',' ')}",fontsize=4.8,va='center',color=cc); off+=1
a.axvline(0,color='k',lw=0.4,ls=':'); a.set_xlim(-9,16); a.set_yticks([]); a.set_xlabel("PA offset from the ridge (deg)"); a.set_title("(c) profile across the ridge (units of side scatter)",fontsize=6.5)
# (d) tilt vs r
a=ax[3]; rt=np.linspace(1.8,3.0,60); 
Tr=np.array(R['trace']); rq,pq=Tr[:,0],ndimage.median_filter(Tr[:,1],5,mode='nearest'); r0=np.arange(1.9,2.71,0.1); tl=[];te=[]
for x in r0:
    s_=abs(rq-x)<=0.15+1e-6; q_,c_=np.polyfit(rq[s_]-x,pq[s_],1,cov=True); f_=np.pi/180*x; tl.append(np.degrees(np.arctan(f_*q_[0]))); te.append(np.degrees(f_*np.sqrt(5*c_[0,0])))
a.errorbar(r0,tl,yerr=te,fmt='o-',color='r',ms=2.8,lw=0.9,elinewidth=0.7,capsize=1.5,label='ridge, this work'); print('tilt',[(round(x,1),round(t,1),round(e,1)) for x,t,e in zip(r0,tl,te)]); print('PA',[(round(x,2),round(float(pq[np.argmin(abs(rq-x))]),1)) for x in (1.8,2.0,2.4,2.6,2.8,2.85,2.9,3.0)])
rk_=np.array(kr['r']); pk_=np.array([np.nan if v is None else v for v in kr['km']]); m=np.isfinite(pk_)&(rk_>=1.75)&(rk_<=2.4); ck=np.polyfit(rk_[m],pk_[m],1); rk=np.linspace(1.75,2.4,40); a.plot(rk,tilt(lambda r: np.polyval(ck,r),rk),'-',color='#c09000',label='ridge, Belbimbre (linear PA(r) fit)')
for rss,ls in ((2.5,'-'),(3.0,'--'),(3.5,':')):
    z=np.load(f"pfss_pos_rss{rss}.npz"); xg=z['x']; D=z['delta']; vals=[]
    for r_ in rt:
        p_=np.radians(ridge(r_)); Xp=-r_*np.sin(p_); Yp=r_*np.cos(p_); i_=int(round((Yp-xg[0])/(xg[1]-xg[0]))); j_=int(round((Xp-xg[0])/(xg[1]-xg[0])))
        vals.append(np.nanmedian(D[max(0,i_-1):i_+2,max(0,j_-1):j_+2]) if 0<=i_<len(xg) and 0<=j_<len(xg) else np.nan)
    a.plot(rt,vals,color='g',ls=ls,lw=0.8,label=f"PFSS field, $R_{{ss}}$={rss}")
a.axhline(0,color='k',lw=0.4); a.set_xlabel(r"$r$ ($R_\odot$)"); a.set_ylabel("tilt from radial (deg; − = poleward)"); a.legend(fontsize=5.3); a.set_ylim(-30,25); a.set_title("(d) tilt of the ridge vs r",fontsize=6.5)
plt.tight_layout(); FS.save(fig,"fig_ne_ray_campaign_v3"); print("saved")
