import numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
import figstyle as FS, ne_atlas as NA, base as B
FS.setup()
PA=np.load("polar_pa.npy"); RR=np.load("polar_r.npy"); Pp=np.load("polar_hdr6.npy"); Pbg=np.load("polar_bg.npy"); M=np.load("polar_psi_tB.npy")
CORR=np.load("polar_extcorr.npy")   # differential extinction + illumination gradient
K=(Pp-Pbg)*CORR/B.C_CAL-NA.F_corona(RR[:,None],PA[None,:])
def nrgf(A,valid=None):
    """log brightness minus a smooth (cubic in log r) fit to the azimuthal median -> no coverage-induced banding"""
    L=np.log(np.where(A>0,A,np.nan)); med=np.nanmedian(L,axis=1); rr=RR[sel]; ok=np.isfinite(med)
    c=np.polyfit(np.log(rr[ok]),med[ok],3); return (L-np.polyval(c,np.log(rr))[:,None])/0.6
fig=plt.figure(figsize=(FS.COL2,FS.COL2*0.62)); gs=fig.add_gridspec(3,2,height_ratios=[1,1,1.05],hspace=0.5,wspace=0.30)
sel=(RR>=1.2)&(RR<=3.3)
pa2=((PA+90)%360)-90; o=np.argsort(pa2)
for k,(A,t) in enumerate(((K,"eclipse K corona (this work, corrected), radially normalised"),(M,"PSI MHD model tB (18:29 UT), radially normalised"))):
    a=fig.add_subplot(gs[k,:]); N=nrgf(A[sel]); N=N[:,o]
    a.imshow(N,origin='lower',aspect='auto',extent=[pa2[o][0],pa2[o][-1],1.2,3.3],cmap='gray',vmin=-1.8,vmax=1.8)
    a.set_ylabel(r"$r$ ($R_\odot$)",fontsize=6.5); a.set_title(f"({'ab'[k]}) "+t,fontsize=6.5,pad=2); a.set_xticks(np.arange(-90,271,30)); a.set_xticklabels([f"{(x)%360:.0f}" for x in np.arange(-90,271,30)],fontsize=5.5)
    a.tick_params(labelsize=5.5)
# ratio model/obs vs PA at 1.5, 1.8, 2.2 and the azimuthal cross-correlation
a=fig.add_subplot(gs[2,0])
for r,col in ((1.5,'k'),(1.8,'tab:blue'),(2.2,'tab:red')):
    s=np.abs(RR-r)<0.03
    kk=np.nanmean(K[s],axis=0); q=np.where(kk>0.15*np.nanmedian(kk),np.nanmean(M[s],axis=0)/kk,np.nan)
    qs=ndimage.uniform_filter1d(np.nan_to_num(q,nan=0),9,mode='wrap')/np.maximum(ndimage.uniform_filter1d(np.isfinite(q).astype(float),9,mode='wrap'),1e-6); qs[~np.isfinite(q)]=np.nan
    a.semilogy(pa2[o],qs[o],color=col,lw=0.8,label=f"{r} $R_\\odot$")
a.axhline(1,color='0.5',lw=0.5); a.set_ylim(0.15,4); a.set_yticks([0.2,0.3,0.5,1,2,3]); a.set_yticklabels(['0.2','0.3','0.5','1','2','3']); a.set_xlim(-90,270); a.set_xticks(np.arange(-90,271,60)); a.set_xticklabels([f"{x%360:.0f}" for x in np.arange(-90,271,60)])
a.set_xlabel("position angle (deg)",fontsize=6.5); a.set_ylabel("MHD / eclipse",fontsize=6.5); a.tick_params(labelsize=5.5)
a.legend(fontsize=5.5,frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(0.0,1.0),borderaxespad=0.1,handlelength=1.5)
a.text(0.98,0.06,"(c)",transform=a.transAxes,fontsize=7,ha="right")
b=fig.add_subplot(gs[2,1]); pc=json.load(open("mhd_match_kcor.json"))
bands=list(pc.keys()); x=np.arange(len(bands)); wdt=0.26
for off,key,col,lab in ((-wdt,"eclipse_vs_kcor","0.35","eclipse vs K-Cor"),(0,"eclipse_vs_mhd","tab:blue","eclipse vs MHD"),(wdt,"kcor_vs_mhd","tab:orange","K-Cor vs MHD")):
    b.bar(x+off,[pc[k][key] for k in bands],wdt,color=col,label=lab)
b.set_xticks(x); b.set_xticklabels([k.replace("-","–")+"\n$R_\\odot$" for k in bands],fontsize=5); b.set_ylim(-0.8,1.15); b.axhline(0,color='k',lw=0.4)
b.set_ylabel("structure correlation",fontsize=6.5); b.tick_params(labelsize=5.5); b.legend(fontsize=5,frameon=False,loc='lower left',ncol=1); b.text(0.98,0.88,"(d)",transform=b.transAxes,fontsize=7,ha='right')
FS.save(fig,"figC1_mhd_comparison"); print("ok")
