"""Joint solution: receiver clock error X(t) (s) from all lines, then carrier phase of every station relative to it.
phase of line s=+-1 of station c:  2*(2 pi eps_c t + 2 pi f_c X(t) + phi_c(t)) + s*beta_c(t)"""
import numpy as np, sys
FC=dict(DHO=23400.,GQD=22100.,NAA=24000.); ST=('DHO','GQD','NAA'); RUNS=dict(A=[18],B=list(range(11)),C=list(range(11,18))); T00=dict(A=913.0,B=1492.6,C=7773.15)
FS=11998.902
hms=lambda t:'%02d:%02d:%02d'%((t+61200)//3600,(t+61200)%3600//60,(t+61200)%60)
hm=lambda t:'%02d:%04.1f'%((t+61200)//3600,(t+61200)%3600/60)
def load(run,tag='w9_110_1.5',st=ST):
    o={c:[] for c in st}; t=[]
    for i in RUNS[run]:
        z=np.load('ln_%s_%02d.npz'%(tag,i)); t.append(z['t']); [o[c].append(z[c]) for c in st]
    return np.concatenate(t),{c:np.concatenate(o[c],1).astype(complex) for c in st}
def noisevar(L): # white-noise level from the high-frequency part of 0.5-s samples (above 0.6 Hz)
    d=L[:,2:]-L[:,:-2]; return 1
EPS0={'DHO':.0976-4.7e-6*4150+.0032,'GQD':.0976-4.7e-6*2850,'NAA':.0976-4.7e-6*4750}
def solve(t,L,win=20.,iters=4,verbose=False,use=ST,smooth=15.):
    """returns grid clock phase X(t) and derotated lines"""
    dt=.5; tt=t-t[0]; Y={c:L[c]*np.exp(-2j*np.pi*2*EPS0[c]*tt) for c in L}
    sig={c:np.array([np.median(np.abs(np.diff(Y[c][k]))**2) for k in (0,1)]) for c in L}
    # coarse: kappa by maximising summed line power in windows
    kap=np.arange(-900e-9,700e-9,5e-9); n=int(win/dt); C=np.arange(n//2,len(tt)-n//2,n//4); P=np.zeros((len(C),len(kap)))
    for a,cc in enumerate(C):
        s=slice(cc-n//2,cc+n//2); x=tt[s]-tt[cc]
        if x[-1]-x[0]>win*1.2: continue
        for c in use:
            E=np.exp(-2j*np.pi*2*FC[c]*np.outer(kap,x))
            for k in (0,1): P[a]+=np.abs(E@Y[c][k][s])**2/sig[c][k]
    # Viterbi-like smooth path: dynamic programming with quadratic penalty on kappa changes
    P=P/np.median(P)*1.; pen=(np.subtract.outer(kap,kap)/40e-9)**2; S=P[0]*0; S=P[0].copy(); bk=[]
    sc=1/np.median(np.max(P,1))*30
    P=P*sc; S=P[0].copy()
    for a in range(1,len(C)):
        q=S[None,:]-pen; j=q.argmax(1); bk.append(j); S=q[np.arange(len(kap)),j]+P[a]
    j=S.argmax(); path=[j]
    for b in bk[::-1]: j=b[j]; path.append(j)
    ka=kap[np.array(path[::-1])]; kg=np.interp(tt,tt[C],ka); X=np.concatenate([[0],np.cumsum((kg[1:]+kg[:-1])/2*np.diff(tt))])
    # refine with phases relative to per-station slowly varying phases
    for it in range(iters):
        n=int((10,6,4,4)[min(it,3)]/dt); nb=len(tt)//n; tb=tt[:nb*n].reshape(nb,n).mean(1); num=0; den=0; Z={}
        for c in use:
            z=[ (Y[c][k]*np.exp(-2j*np.pi*(2*FC[c]+(-100,100)[k])*X))[:nb*n].reshape(nb,n).mean(1) for k in (0,1)]
            # reference: heavily smoothed phasor (about 3 min)
            m=int(180/(n*dt))|1; ker=np.hanning(m+2)[1:-1]
            for k in (0,1):
                r=np.convolve(np.pad(z[k],m//2,mode='edge'),ker,'valid'); e=np.angle(z[k]*r.conj()); w=np.abs(r)**2/sig[c][k]*(4*np.pi*FC[c])**2; num=num+w*e/(4*np.pi*FC[c]); den=den+w
        d=num/den; X=X+np.interp(tt,tb,d)
    return tt,X,Y
def phases(tt,X,Y,bl=10.,ref=0.):
    """block means of the derotated lines; carrier phase mod 180 deg after a straight-line fit of the bit timing"""
    n=int(bl/.5); nb=len(tt)//n; o={'t':tt[:nb*n].reshape(nb,n).mean(1)}
    for c in Y:
        z=np.array([(Y[c][k]*np.exp(-2j*np.pi*(2*FC[c]+(-100,100)[k])*X))[:nb*n].reshape(nb,n).mean(1) for k in (0,1)]); nv=np.array([(np.abs(np.diff((Y[c][k]*np.exp(-2j*np.pi*(2*FC[c]+(-100,100)[k])*X))[:nb*n].reshape(nb,n),axis=1))**2).mean(1)/2/n for k in (0,1)])
        o[c]=z; o[c+'_nv']=nv
    return o
def timing(o,c,deg=1):
    z=o[c]; w=np.abs(z[0])*np.abs(z[1]); m=max(3,int(60/np.median(np.diff(o['t']))))|1; q=np.convolve(np.pad(z[1]*z[0].conj(),m//2,mode='edge'),np.ones(m),'valid'); b=np.unwrap(np.angle(q)); p=np.polyfit(o['t'],b,deg,w=np.abs(q)); return p,np.polyval(p,o['t']),b
if __name__=='__main__':
    tag=sys.argv[1] if len(sys.argv)>1 else 'w9_110_1.5'
    for run in 'ABC':
        t,L=load(run,tag); tt,X,Y=solve(t,L); o=phases(tt,X,Y); o['T']=o['t']+t[0]+T00[run]; sv={'T':o['T'],'X':X,'tt':tt}
        print(run,hms(o['T'][0]),hms(o['T'][-1]),len(o['T']))
        for c in ST:
            p,b,raw=timing(o,c); z=o[c][1]*np.exp(-.5j*b)+o[c][0]*np.exp(.5j*b); ph=np.unwrap(np.angle(z))/2; coh=np.abs(z)/(np.abs(o[c][0])+np.abs(o[c][1])); nv=o[c+'_nv'].sum(0); err=np.degrees(np.sqrt(nv/2)/np.abs(z)/2)
            print('  ',c,'bit-timing slope %.3e rad/s, rms about the line %.3f rad; max 10-s phase step %.1f deg; median formal error %.2f deg; coherence of two lines min %.2f'%(p[0],np.std(raw-b),np.degrees(np.abs(np.diff(ph)).max()),np.median(err),coh.min()))
            sv[c]=np.degrees(ph); sv[c+'_e']=err; sv[c+'_z']=o[c]; sv[c+'_nv']=o[c+'_nv']; sv[c+'_b']=b
        np.savez('sol_%s_%s.npz'%(tag,run),**sv)
