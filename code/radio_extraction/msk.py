"""Whitened, robustly weighted, decision-directed coherent MSK receiver (independent analysis)."""
from common import *
import time
R0=200.0; ETA0=-4.9e-6
NOM={'DHO':23400.,'GQD':22100.,'NAA':24000.,'RDL':21100.123,'JXN':16400.,'ANT':19580.}
def off(f): return 0.0976-4.7e-6*(f-19250.)      # apparent RF offset of a true frequency f (Hz)
_ck=None
class Clock:
    """extra carrier phase from the measured drift of the receiver clock; t0 = segment start (s after 17:00)"""
    def __init__(s,t0,n,f):
        global _ck
        if _ck is None: _ck=np.load(D+'clock.npz')
        s.g=np.arange(0,n/FS+2,1.0); kap=np.interp(t0+s.g,_ck['T'],np.convolve(np.pad(_ck['kappa'],1,mode='edge'),np.ones(3)/3,'valid')); s.p=2*np.pi*f*np.concatenate([[0],np.cumsum((kap[1:]+kap[:-1])/2)])
    def __call__(s,t): return np.interp(t,s.g,s.p)
def lines(V,n,fc,bl=10.,clk=None):
    """phases of the squared-signal lines at +-100 Hz in blocks: V = matched data"""
    y=ss.resample_poly(band(V,fc,170,301),1,12); fs=FS/12; t=np.arange(len(y))/fs
    if clk is not None: y=y*np.exp(-1j*clk(t))
    a2=np.abs(y)**2; y2=np.where(a2>10*np.median(a2),0,y*y)
    nb=max(1,int(round(len(y)/fs/bl))); ed=np.linspace(0,len(y),nb+1).astype(int); out=[]
    r=R0*(1+ETA0)/2
    for i,j in zip(ed[:-1],ed[1:]):
        out.append([t[i:j].mean(),(y2[i:j]*np.exp(-2j*np.pi*r*t[i:j])).mean(),(y2[i:j]*np.exp(2j*np.pi*r*t[i:j])).mean(),np.mean(np.abs(y2[i:j]))])
    return np.array(out)
def smooth_unwrap(z,win):
    w=np.ones(win); m=min(win//2,len(z)-1)
    if len(z)<3: s=z
    else: s=np.convolve(np.pad(z,win//2,mode='reflect') if len(z)>win//2 else np.pad(z,win//2,mode='edge'),w,'valid')
    return np.unwrap(np.angle(s)),np.abs(s)
class Track:
    """carrier phase theta(t) [rad], bit epoch tau(t) [s] on a coarse grid; phase reference exp(i(2 pi (fc-F0) t + theta))"""
    def __init__(s,L,fc,win=3,clk=None):
        s.clk=clk
        t=L[:,0].real; Lp,Lm=L[:,1],L[:,2]; T=1/(R0*(1+ETA0)); s.T=T; s.fc=fc; s.t=t
        dt=np.unwrap(np.angle(np.convolve(np.pad(Lp*Lm.conj(),win//2,mode='edge'),np.ones(win),'valid')))
        p=np.polyfit(t,dt,1) if len(t)>4 else [0,np.angle((Lp*Lm.conj()).sum())]
        s.pt=p; s.tau=lambda q: -T/(2*np.pi)*np.polyval(p,q)
        z=Lp*np.exp(1j*np.pi*s.tau(t)/T)+Lm*np.exp(-1j*np.pi*s.tau(t)/T)
        ph,_=smooth_unwrap(z,win); s.th=ph/2
    def theta(s,q): return np.interp(q,s.t,s.th)+(s.clk(q) if s.clk is not None else 0)
def symbols(V,tr,C=None):
    """matched-filter outputs c_k (carrier removed, j^-k removed) at all whole symbols"""
    n=len(V); T=tr.T
    k0=int(np.ceil((0-tr.tau(0))/T))+1; k1=int(np.floor((n/FS-tr.tau(n/FS))/T))-1
    k=np.arange(k0,k1+1); tk=k*T; tk=k*T+tr.tau(tk)
    m=np.arange(n)/FS; ph=2*np.pi*np.mod((tr.fc-F0)*m,1.0)+tr.theta(m)
    y=(V*np.exp(-1j*ph)).astype(np.complex64)
    q=np.arange(-61,62)/FS; p=np.where(np.abs(q)<T,np.cos(np.pi*q/2/T),0).astype(np.float32)
    c=ss.oaconvolve(y,p,mode='same')
    u=tk*FS; i=np.floor(u).astype(int); f=(u-i).astype(np.float32); i=np.clip(i,1,n-3)
    # cubic Lagrange interpolation
    ck=(-f*(f-1)*(f-2)/6)*c[i-1]+((f+1)*(f-1)*(f-2)/2)*c[i]+(-(f+1)*f*(f-2)/2)*c[i+1]+((f+1)*f*(f-1)/6)*c[i+2]
    return k,tk,ck*np.array([1,-1j,-1,1j])[np.mod(k,4)]
def wave(n,tr,k,a):
    """unit-amplitude waveform sum_k a_k j^k p(t-tk) exp(i carrier) on samples 0..n-1"""
    T=tr.T; m=np.arange(n)/FS; r=(m-tr.tau(m))/T; q=np.floor(r).astype(int); f=(r-q).astype(np.float32)
    A=np.zeros(k[-1]-k[0]+5+2000,np.complex64); base=k[0]-1000; A[k-base]=a*np.array([1,1j,-1,-1j])[np.mod(k,4)]
    A=A[:]; ii=np.clip(q-base,0,len(A)-2)
    s=A[ii]*np.cos(np.pi/2*f)+A[ii+1]*np.sin(np.pi/2*f)
    ph=2*np.pi*np.mod((tr.fc-F0)*m,1.0)+tr.theta(m)
    return (s*np.exp(1j*ph)).astype(np.complex64)
class White:
    """per-chunk AR whitening + weights; keeps h and w so that they can be applied to data and templates alike"""
    def __init__(s,k,n,chunk=30.): 
        nc=max(1,int(round(n/FS/chunk))); s.ed=np.linspace(0,n,nc+1).astype(int); s.n=n
        ph=mainsphase(k,n); s.b=np.floor(np.mod(ph/(4*np.pi),1)*NB).astype(np.int16); s.h=[None]*nc; s.v=[None]*nc
    def fit(s,x,nit=3,p=32):
        s.w=np.empty(s.n,np.float32)
        for c,(i,j) in enumerate(zip(s.ed[:-1],s.ed[1:])):
            b=s.b[i:j]
            if s.h[c] is None: h,e,w,v=whiten(x[i:j],b,p,nit)
            else:
                e=innov(x[i:j],s.h[c]); v=phasevar(e,b); w=tw(e,v[b])
                for _ in range(nit): h=wls_ar(x[i:j],w,p); e=innov(x[i:j],h); v=phasevar(e,b); w=tw(e,v[b])
            s.h[c]=h; s.v[c]=v; w[:p]=0; s.w[i:j]=w
    def filt(s,x):
        e=np.empty(s.n,np.complex64)
        for c,(i,j) in enumerate(zip(s.ed[:-1],s.ed[1:])): e[i:j]=innov(x[i:j],s.h[c])
        return e
    def match(s,e):
        V=np.zeros(s.n,np.complex64)
        for c,(i,j) in enumerate(zip(s.ed[:-1],s.ed[1:])):
            h=s.h[c]; V[i:j]+=ss.oaconvolve(s.w[i:j]*e[i:j],h[::-1].conj(),mode='full')[len(h)-1:]
        return V
def blocks(num,den,edges):
    c=np.concatenate([[0],np.cumsum(num,dtype=np.complex128)]); d=np.concatenate([[0],np.cumsum(den,dtype=np.float64)])
    return (c[edges[1:]]-c[edges[:-1]]),(d[edges[1:]]-d[edges[:-1]])
