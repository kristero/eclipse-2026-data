import numpy as np, json
exec(open("reg_polar3.py").read().split("Rs0=RSUN_AS/1.262")[0])
Rs0=RSUN_AS/1.262
for (cx,cy,lab) in ((1403.9,2263.4,"geometric Sun centre"),(mx,my,"Moon centre"),(1415.1,2278.9,"2D K-Cor fit centre")):
    ths=np.arange(14.0,19.51,0.1); cc=np.array([score((t,cx,cy,Rs0)) for t in ths])
    j=np.argmax(cc); p=np.polyfit(ths[max(0,j-8):j+9],cc[max(0,j-8):j+9],2); tv=-p[1]/(2*p[0])
    # half-width where NCC drops by 0.01 as a rough error scale
    print(f"{lab:22s}: theta peak {ths[j]:.2f} (parabola {tv:.2f}) NCC {cc[j]:.4f}")
# split-sample robustness with geometric centre: PA halves / radius halves
cx,cy=1403.9,2263.4
HO_full=None
def score_mask(q,sel):
    th,cx,cy,Rs=q
    HO=hp(ours_polar(th,cx,cy,Rs)); ok=np.isfinite(HO)&np.isfinite(HK)&sel
    a=HO[ok]; b=HK[ok]; a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
res=[]
for name,sel in (("PA 0-180",P<np.pi),("PA 180-360",P>=np.pi),("r<1.8",Rg<1.8),("r>=1.8",Rg>=1.8),("PA 90-270",(P>np.pi/2)&(P<1.5*np.pi)),("PA 270-90",(P<np.pi/2)|(P>1.5*np.pi))):
    ths=np.arange(14.0,19.51,0.1); cc=np.array([score_mask((t,cx,cy,Rs0),sel) for t in ths]); j=np.argmax(cc)
    res.append(ths[j]); print(f"  subset {name:10s}: theta {ths[j]:.2f} NCC {cc[j]:.3f}")
print("subset spread (std):",np.std(res))
