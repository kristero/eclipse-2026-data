from common import *
import pickle,glob
STAMP0={0:97.078,1:676.637,12:60.515}   # start stamps for files without a usable first stamp
def starts():
    d={}
    for k,(n,t0) in enumerate(files()):
        d[k]=(STAMP0[0]+815.95) if k==0 else (STAMP0[1]+815.95 if k==1 else (STAMP0[12]+7712.63 if k==12 else float(t0)))
    return d
def collect():
    st=starts(); C={}; 
    for f in sorted(glob.glob(D+'res/r*.pkl')):
        o=pickle.load(open(f,'rb')); t=st[o['file']]+o['i0']/FS
        for c in o:
            if c in('i0','file') or c.startswith('_'): continue
            q=o[c]; C.setdefault(c,[]).append(np.array([t+q['t'],q['N'],q['D'],q['Q'],q['th'],np.repeat(np.interp(np.arange(len(q['t']))/len(q['t']),np.linspace(0,1,len(q['snr'])),q['snr']),1),np.full(len(q['t']),o['file']),q['C2'],q['G2'],q['P2'],o['_ev']],dtype=complex))
        # weighted noise level: harmonic mean of phase variance per chunk
    C={c:np.concatenate(v,1) for c,v in C.items()}
    return C
