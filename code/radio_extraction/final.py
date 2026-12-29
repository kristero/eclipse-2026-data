from coll import *
import json
d=np.load(D+'amp1s.npz'); C=np.load(D+'coll.npz'); g=np.load(D+'gainz_s0.06_d1.npz'); ST=('DHO','GQD','NAA')
bs=np.array([-9,-7.5,-5,-2.5,-.5,1,3.4,4,5,6.4,7,8.6,10,12,16.]); LB=20*np.log10([.55,.6,.65,.72,.84,.92,.94,.955,.965,.974,.982,.984,.990,.993,.995]); SB=np.interp(bs,[-9,-7.5,-2.5,-.5,3.5,6,10],20*np.log10([.74,.77,.80,.825,.835,.845,.852]))
t=d['t']; n=10; m=len(t)//n; rb=lambda z:z[:m*n].reshape(m,n)
T=rb(t).mean(1); gap=rb(t)[:,-1]-rb(t)[:,0]>n+1; G=rb(d['G']); lin=lambda z:10**(z/20)
out={'T':T,'G':G.mean(1)}
for c in ST:
    q=C[c]; w=lin(-G); # refer every second to the receiver input before averaging
    A=(rb(np.abs(q[1]))*w).sum(1)/rb(q[2].real).sum(1); snr=10*np.log10(np.median(rb(q[5].real),1)); L=20*np.log10(A/32767)-np.interp(snr,bs,LB)
    # coherent-over-3 s magnitude would remove the Rice bias at low SNR; the square law handles that regime
    Q=10*np.log10(np.abs((rb(q[7])*w**2).sum(1))/rb(q[8].real).sum(1))-20*np.log10(32767)-np.interp(snr,bs,SB)
    R=20*np.log10(rb(np.abs(q[1])).sum(1)/rb(q[2].real).sum(1)/32767)-np.interp(snr,bs,LB)
    for a in (L,Q,R): a[gap]=np.nan
    out[c]=L; out[c+'_sq']=Q; out[c+'_raw']=R; out[c+'_snr']=snr
np.savez(D+'final10s.npz',**out)
def loc(y,t0,hw=150.,deg=1):
    m=(np.abs(T-t0)<hw)&np.isfinite(y)
    if m.sum()<8: return np.nan,np.nan,0
    x=(T[m]-t0)/hw; k=np.ones(m.sum(),bool)
    for _ in range(4):
        p=np.polyfit(x[k],y[m][k],deg); r=y[m]-np.polyval(p,x); s=1.4826*np.median(np.abs(r[k]))+1e-3; k=np.abs(r)<4*s
    M=np.vander(x[k],deg+1); cv=np.linalg.inv(M.T@M); r=r[k]; rho=np.clip(np.corrcoef(r[:-1],r[1:])[0,1],0,.9); 
    return p[-1],r.std()*np.sqrt(cv[-1,-1]*(1+rho)/(1-rho)),k.sum()
def h(s): a=[float(v) for v in s.split(':')]; return (a[0]-17)*3600+a[1]*60+(a[2] if len(a)>2 else 0)
ref={c:loc(out[c],h('17:20'),150)[0] for c in ST}; print('reference (17:20) dB re input full scale',ref)
rows=[]
print('UTC     '+'  '.join('%s: corr  stat  raw   sq  snr'%c for c in ST)+'  gain')
for t0 in np.arange(h('17:17:30'),h('20:07'),150.):
    if (t0-h('17:17:30'))%300>1 and False: continue
    r=[hms(t0)]
    for c in ST:
        a,e,k=loc(out[c],t0); s=loc(out[c+'_sq'],t0)[0]; w=loc(out[c+'_raw'],t0)[0]; r+=[a-ref[c],e,w-loc(out[c+'_raw'],h('17:20'))[0],s-loc(out[c+'_sq'],h('17:20'))[0],loc(out[c+'_snr'],t0)[0]]
    r.append(loc(out['G'],t0)[0]-loc(out['G'],h('17:20'))[0]); rows.append(r)
    print(r[0],' '.join(('%6.2f %4.2f %6.2f %6.2f %4.1f |'%tuple(r[1+5*i:6+5*i])) for i in range(3)),'%5.2f'%r[-1])
