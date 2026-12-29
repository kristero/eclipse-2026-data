import numpy as np, json
from scipy import optimize
d=json.load(open("fan_hough.json"))
def m_pow(p,pa): k,ax=p; return np.degrees(np.arctan(k*np.radians(pa-ax)))
def m_foc(p,pa,r): dd,ax=p; dp=np.radians(pa-ax); return np.degrees(np.arctan2(dd*np.sin(dp),r-dd*np.cos(dp)))
res={}
allpa=[];allt=[];allw=[];allr=[]
for rr in ("1.38","1.46","1.54"):
    pa=np.array(d[rr]['pa']); t=np.array(d[rr]['tilt'],dtype=float); s=np.abs(np.array(d[rr]['S'],dtype=float))
    ok=np.isfinite(t)&(pa>=150)&(pa<=226)&np.isfinite(s)
    allpa+=list(pa[ok]); allt+=list(t[ok]); allw+=list(s[ok]); allr+=[float(rr)]*ok.sum()
allpa=np.array(allpa); allt=np.array(allt); allw=np.array(allw); allr=np.array(allr)
w=allw/np.median(allw)
def fit(model,x0,args,pa,t,w):
    f=optimize.least_squares(lambda p:(model(p,pa,*args)-t)*np.sqrt(w),x0,loss='soft_l1',f_scale=10.0)
    return f
rng=np.random.default_rng(1)
for name,model,x0,extra in (("power",m_pow,[0.7,180.0],()),("focus",m_foc,[0.5,180.0],(allr,))):
    f=fit(model,x0,extra,allpa,allt,w)
    # bootstrap in 3-deg blocks (neighbouring PA pixels are correlated)
    blocks=np.floor(allpa/3.0).astype(int); ub=np.unique(blocks); bs=[]
    for b in range(300):
        pick=rng.choice(ub,len(ub)); idx=np.concatenate([np.nonzero(blocks==q)[0] for q in pick])
        ex=tuple(a[idx] for a in extra)
        fb=fit(model,f.x,ex,allpa[idx],allt[idx],w[idx]); bs.append(fb.x)
    bs=np.array(bs)
    resid=model(f.x,allpa,*extra)-allt
    res[name]=dict(p=f.x.tolist(),boot_std=bs.std(0).tolist(),rms=float(np.sqrt(np.average(resid**2,weights=w))),n=int(len(allpa)))
    print(name,"params",np.round(f.x,3),"+-",np.round(bs.std(0),3),"w-rms",round(res[name]['rms'],1))
# dipole-like reference: tan(delta)=tan(dphi)/2 with free axis
def m_dip(p,pa): ax=p[0]; return np.degrees(np.arctan(np.tan(np.radians(pa-ax))/2))
f=optimize.least_squares(lambda p:(m_dip(p,allpa)-allt)*np.sqrt(w),[180.0],loss='soft_l1',f_scale=10.0)
r_=m_dip(f.x,allpa)-allt; res['dipole']=dict(p=f.x.tolist(),rms=float(np.sqrt(np.average(r_**2,weights=w))))
print("dipole axis",f.x,"w-rms",round(res['dipole']['rms'],1))
# binned table for the paper
tab=[]
for p0 in range(150,226,6):
    s=(allpa>=p0)&(allpa<p0+6)
    if s.sum()<10: continue
    a=np.radians(allt[s]); ww=w[s]
    mean=0.5*np.degrees(np.arctan2((ww*np.sin(2*a)).sum(),(ww*np.cos(2*a)).sum()))
    # scatter
    sd=np.sqrt(np.average((allt[s]-mean)**2,weights=ww))
    tab.append((p0+3,round(float(mean),1),round(float(sd/np.sqrt(max(s.sum()/12,1))),1)))
print("binned tilt (PA, mean, err):",tab)
res['binned']=tab
json.dump(res,open("fan_fit.json","w"),indent=1)
