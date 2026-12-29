import sys; sys.path.insert(0,'.')
from lib import *
from scipy.optimize import least_squares
zz=np.load('DATA/work/radio/model/input.npz'); mt=zz['minute_utc']*60.-61200
chi=lambda c:(lambda t:np.interp(t,mt,zz[c+'_zen'].mean(0)))
chiG,chiD,chiN=chi('Skelton'),chi('DHO38'),chi('Cutler'); TK=61200
def series(p,src):
    if src=='old': f=lambda r:old(p,r)
    else: f=lambda r:diff(mine(src,r),p)[:2]
    TB,dB=f('B'); TC,dC=f('C'); return TB,dB,TC,dC
def poly_base(T,d,W,deg):
    m=np.zeros(len(T),bool)
    for a,b in W: m|=(T>H(a))&(T<H(b))
    x=(T-5500)/1000; return np.polyval(np.polyfit(x[m],d[m],deg),x)
def evening(TB,dB,TC,dC,sgn,W=(('17:25','18:15'),),WC=(('19:14','19:44'),),post=()):
    """a+b t + k exp((chi_G-90)/w), one slope for both runs, separate constants; fitted outside the eclipse bump"""
    m=np.zeros(len(TB),bool); n=np.zeros(len(TC),bool)
    for a,b in tuple(W)+tuple(post): m|=(TB>H(a))&(TB<H(b))
    for a,b in WC: n|=(TC>H(a))&(TC<H(b))
    T=np.r_[TB[m],TC[n]]; d=np.r_[dB[m],dC[n]]; c=np.r_[np.zeros(m.sum()),np.ones(n.sum())]; best=None
    for w in np.arange(1.5,15.1,.25):
        X=np.c_[1-c,c,(T-5500)/1000,np.exp((chiG(T)-90)/w)]; s=np.r_[np.full(m.sum(),1/m.sum()**.5),np.full(n.sum(),1/n.sum()**.5)]; q=np.linalg.lstsq(X*s[:,None],d*s,rcond=None)[0]; r=((d-X@q)*s); 
        if best is None or r@r<best[0]: best=(r@r,w,q)
    _,w,q=best; return q[0]+q[2]*(TB-5500)/1000+q[3]*np.exp((chiG(TB)-90)/w),w,q
def shape(T,r,sg):
    """peak value (mean of +-1 min round the extreme of a smoothed curve), time, full width at half maximum"""
    g=np.arange(H('18:12'),H('18:56'),5.); K=lambda s:np.array([np.sum(r*np.exp(-.5*((T-t)/s)**2))/np.sum(np.exp(-.5*((T-t)/s)**2)) for t in g]); y=K(60.)*sg
    c=(g>H('18:22'))&(g<H('18:46')); i=np.where(c)[0][y[c].argmax()]; pk=y[i]
    if pk<=0: return sg*pk,g[i],np.nan
    l=i; 
    while l>0 and y[l]>pk/2: l-=1
    u=i
    while u<len(g)-1 and y[u]>pk/2: u+=1
    return sg*pk,g[i],(g[u]-g[l])/60 if l>0 and u<len(g)-1 else np.nan
WIDE=(('17:25','18:15'),('18:45','19:07:10')); 
FAM=[('linear, 17:25-18:15 + 18:45-19:07',WIDE,1),('quadratic, same',WIDE,2),('cubic, same',WIDE,3),
 ('linear, before only 17:25-18:15',WIDE[:1],1),('linear, before only 17:45-18:18',(('17:45','18:18'),),1),
 ('linear, near 18:05-18:18 + 18:46-18:54',(('18:05','18:18'),('18:46','18:54')),1),('linear, 17:45-18:18 + 18:50-19:07',(('17:45','18:18'),('18:50','19:07:10')),1),
 ('quadratic, 17:45-18:18 + 18:48-19:07',(('17:45','18:18'),('18:48','19:07:10')),2),('cubic, 17:25-18:18 + 18:50-19:07',(('17:25','18:18'),('18:50','19:07:10')),3),('quadratic, 17:25-18:10 + 18:55-19:07',(('17:25','18:10'),('18:55','19:07:10')),2)]
def table(src,p):
    TB,dB,TC,dC=series(p,src); w=TB<H('19:07:10'); TB,dB=TB[w],dB[w]; sg={'NAA_GQD':-1,'DHO_GQD':1,'DHO_NAA':1}[p]; R=[]
    for n,W,deg in FAM: r=dB-poly_base(TB,dB,W,deg); R.append((n,)+shape(TB,r,sg)+(r,))
    for n,kw in (('sunset term from 19:14-19:44 (zenith angle), slope from 17:25-18:15',{}),('sunset term, 19:14-19:35',dict(WC=(('19:14','19:35'),))),('sunset term, before = 17:40-18:18',dict(W=(('17:40','18:18'),))),('sunset term, also through 18:55-19:07',dict(post=(('18:55','19:07:10'),)))):
        b,wd,q=evening(TB,dB,TC,dC,sg,**kw); r=dB-b; R.append((n+' [w=%.1f deg]'%wd,)+shape(TB,r,sg)+(r,))
    return TB,R
if __name__=='__main__':
    for src in ('old','w9_110_1.5'):
        for p in PAIRS:
            T,R=table(src,p); f=FC[p.split('_')[0]]; print(src,p)
            for n,v,t,w,r in R:
                q=lambda a,b:r[(T>H(a))&(T<H(b))].mean(); print('   %-78s %+6.1f deg = %+5.2f us at %s FWHM %4.1f min | residual 17:25-35 %+5.1f, 17:50-18:00 %+5.1f, 18:12-18 %+5.1f, 18:46-50 %+5.1f, 18:58-19:06 %+5.1f'%(n,v,-v/360/f*1e6,hms(t),w,q('17:25','17:35'),q('17:50','18:00'),q('18:12','18:18'),q('18:46','18:50'),q('18:58','19:06')))
