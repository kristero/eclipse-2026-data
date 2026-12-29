from solve import *
IN='DATA/work/radio/indep/'
AD='DATA/work/radio/adv/'
RS={'A':None,'B':1490,'C':7770}; PAIRS=('NAA_GQD','DHO_GQD','DHO_NAA')
def smooth_unwrap(z,nv,m):
    """unwrap a heavily smoothed phasor (m points), then put the short-block phases on the nearest branch"""
    k=np.hanning(m+2)[1:-1]; s=np.convolve(np.pad(z,m//2,mode='reflect',reflect_type='odd') if 0 else np.pad(z,m//2,mode='edge'),k,'valid'); u=np.unwrap(np.angle(s)); return u+np.angle(z*np.exp(-1j*u))
def mine(tag,run,line=None,m=19):
    """phase (deg at each station's own frequency) for both lines together, or for one line only (line=0 lower, 1 upper)"""
    z=np.load('sol_%s_%s.npz'%(tag,run)); o={'T':z['T']}
    for c in ST:
        Z=z[c+'_z']; b=z[c+'_b']; nv=z[c+'_nv']
        if line is None: q=Z[1]*np.exp(-.5j*b)+Z[0]*np.exp(.5j*b); v=nv.sum(0)
        else: q=Z[line]*np.exp((.5j,-.5j)[line]*b); v=nv[line]
        o[c]=np.degrees(smooth_unwrap(q,v,m))/2; o[c+'_e']=np.degrees(np.sqrt(v/2)/np.abs(q)/2)
    return o
def diff(o,p):
    x,y=p.split('_'); r=FC[x]/FC[y]; return o['T'],o[x]-r*o[y],np.hypot(o[x+'_e'],r*o[y+'_e'])
def old(p,run): return np.load(IN+'phase_%s_%d.npy'%(p,RS[run]))
_a=np.load(AD+'phase_clean.npz')
def adv(p):
    k,s={'NAA_GQD':('d22100_24000',-24000),'DHO_GQD':('d23400_22100',23400),'DHO_NAA':('d23400_24000',23400)}[p]; return _a['t']-61200.,_a[k]*s*360e-6
def binm(T,d,ed,fn=np.mean): return np.array([fn(d[(T>=a)&(T<b)]) if ((T>=a)&(T<b)).sum()>1 else np.nan for a,b in zip(ed[:-1],ed[1:])])
def lin(T,d,w=None):
    m=np.isfinite(d) if w is None else np.isfinite(d)&w(T); return d-np.polyval(np.polyfit(T[m]-6000,d[m],1),T-6000)
def H(s): a=[float(v) for v in s.split(':')]; return (a[0]-17)*3600+a[1]*60+(a[2] if len(a)>2 else 0)
