import sys; sys.dont_write_bytecode=True
S='DATA/work/radio'
sys.path.insert(0,S+'/code')
import kiwi_read as K, numpy as np
FS=11998.902; F0=19250.0; D=S+'/indep/'
# start time in s after 17:00:00 UTC; the recorder time stamps (seconds since receiver start) tie the pieces together
def files():
    out=[]
    for n in K.names():
        b=n.split('/')[-1]
        if b.startswith('2026'):
            h,m,s=int(b[9:11]),int(b[11:13]),int(b[13:15]); out.append((n,(h-17)*3600+m*60+s))
        elif 'Anthorn' in b: out.append((n,None))
    return sorted(out,key=lambda q:q[1] if q[1] is not None else 0)
def load(n):
    f,a,g,c=K.read(n)
    x=a[:,0].astype(np.float32)+1j*a[:,1].astype(np.float32)
    return x,g
def hms(t):
    t=float(t)+17*3600; return '%02d:%02d:%02d'%(t//3600,(t%3600)//60,t%60)
import scipy.signal as ss
def band(x,fc,bw,ntap,t0samp=0):
    """mix RF fc to 0 and low-pass (half width bw Hz, Kaiser FIR, ntap odd); same rate"""
    n=np.arange(len(x),dtype=np.float64)+t0samp
    m=np.exp(-2j*np.pi*np.mod((fc-F0)/FS*n,1.0)).astype(np.complex64)
    h=ss.firwin(ntap,bw,window=('kaiser',6.0),fs=FS).astype(np.float32)
    return ss.oaconvolve(x*m,h,mode='same').astype(np.complex64)
def mainsphase(k,nsamp,smooth=9):
    d=np.load(D+'mains.npz'); m=d['FI']==k; z=d['z100'][m]; t=(np.arange(m.sum())+.5)*6000
    # refer to file-local time: phases were computed with file-local t
    f=0.2515*2 # approx offset (Hz) of the 100 Hz line
    r=z*np.exp(-2j*np.pi*0.252*t/FS); w=np.ones(smooth)/smooth
    r=r/abs(r); ph=np.unwrap(np.angle(np.convolve(np.pad(r,smooth//2,mode='edge'),w,'valid')))
    n=np.arange(nsamp)
    return 2*np.pi*(100.252)*n/FS+np.interp(n,t,ph)   # phase of the 100 Hz line, rad
import scipy.linalg as sl
def acf(x,m,p):
    """autocorrelation r[l]=<x[t+l] x*[t]> from unmasked pairs, FFT based"""
    n=len(x); N=1<<int(np.ceil(np.log2(n+p+1)))
    X=np.fft.fft(np.where(m,x,0),N); M=np.fft.fft(m.astype(np.float32),N)
    r=np.fft.ifft(np.abs(X)**2)[:p+1]; c=np.fft.ifft(np.abs(M)**2)[:p+1].real
    return r/np.maximum(c,1)
def arfit(x,m,p,reg=1e-5):
    r=acf(x,m,p); r[0]=r[0].real*(1+reg)
    # taper keeps the masked estimate positive definite
    r=r*np.hanning(2*(4*p)+1)[4*p:4*p+p+1]
    a=sl.solve_toeplitz((r[:p],r[:p].conj()),r[1:p+1])
    return np.concatenate([[1],-a]).astype(np.complex64)
def innov(x,h):
    return ss.oaconvolve(x,h,mode='full')[:len(x)].astype(np.complex64)
def dil(m,a,b):
    """extend True flags by a samples back and b samples forward"""
    c=np.cumsum(np.concatenate([[0],m.astype(np.int32)])); n=len(m); i=np.arange(n)
    return (c[np.minimum(i+a+1,n)]-c[np.maximum(i-b,0)])>0
NB=240
def wls_ar(x,w,p,reg=1e-7):
    """weighted least squares prediction filter [1,-a]; x, w 1-D"""
    n=len(x); R=np.zeros((p+1,p+1),np.complex128); B=60000
    for i in range(p,n,B):
        j=min(n,i+B); V=np.lib.stride_tricks.sliding_window_view(x[i-p:j],p+1)[:,::-1]  # columns lag 0..p
        U=V*np.sqrt(w[i:j])[:,None]; R+=(U.conj().T@U)
    R[np.arange(1,p+1),np.arange(1,p+1)]*=(1+reg)
    a=np.linalg.solve(R[1:,1:],R[1:,0])
    return np.concatenate([[1],-a]).astype(np.complex64)
def phasevar(e,b):
    p=np.abs(e)**2; o=np.argsort(b,kind='stable'); c=np.searchsorted(b[o],np.arange(NB+1)); q=p[o]
    return np.array([np.median(q[c[i]:c[i+1]]) for i in range(NB)])/np.log(2)
def tw(e,v,nu=3.):
    return ((nu+1)/(nu*v+np.abs(e)**2)).astype(np.float32)
def whiten(x,b,p=32,nit=4,h=None,reg=1e-7):
    """returns h, e, w, v(phase)"""
    w=np.ones(len(x),np.float32)
    if h is None:
        s=np.abs(x); w=1/(np.median(s)**2+s**2)
    for it in range(nit):
        h=wls_ar(x,w,p,reg); e=innov(x,h); v=phasevar(e,b); w=tw(e,v[b])
    return h,e,w,v
