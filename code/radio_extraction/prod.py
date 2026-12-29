from pipe import *
from coll import starts
import sys,pickle
ch=dict(NOM); ch.pop('ANT')
if __name__=='__main__':
    k=int(sys.argv[1]); h=int(sys.argv[2])
    x,g=load(files()[k][0]); N=len(x); H=int(np.ceil(N/FS/309))
    if h<H:
        i,j=[int(round(q*N/H)) for q in (h,h+1)]; pad=0
        W=White(k,N); 
        # segment-local whitening object with the file's mains phase
        n=j-i; w=White.__new__(White); nc=max(1,int(round(n/FS/30))); w.ed=np.linspace(0,n,nc+1).astype(int); w.n=n; w.b=W.b[i:j]; w.h=[None]*nc; w.v=[None]*nc
        o,W,S,tot=process(x[i:j],k,ch,nit=(4,2,2),W=w,t0=starts()[k]+i/FS); o['i0']=i; o['file']=k
        # noise density in quiet channels and level statistics per 1 s
        pickle.dump(o,open(D+'res/r%02d_%d.pkl'%(k,h),'wb'))
        print(k,h,{c:(round(float(np.median(np.abs(o[c]['N'])/o[c]['D'])),2),round(float(10*np.log10(np.median(o[c]['snr']))),1)) for c in ch},flush=True)
