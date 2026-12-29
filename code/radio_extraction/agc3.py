"""sample-level inversion of the AGC on a short window; compare with the stations' common 1-s fluctuations"""
from coll import *
from scipy.ndimage import maximum_filter1d,uniform_filter1d
import sys,time
def sim(P,s,dec,c):
    d=1/FS; ar,af=1-np.exp(-d/.002),1-np.exp(-d/.005); dr,df=1-np.exp(-d/(dec*.3)),1-np.exp(-d/dec)
    A=float(P[0]); B=float(np.median(P[:12000])); out=[]; ap=out.append
    for p in P.tolist():
        if p>A: A+=ar*(p-A)
        else: A+=af*(p-A)
        if p>B: B+=dr*(p-B)
        else: B+=df*(p-B)
        ap(A if A>B else B)
    return c+(s-1)*np.array(out)
def inv(ly,s,dec,W=.018,DL=.015,nit=20):
    c=20*np.log10(.7); w=int(W*FS); dl=int(DL*FS); u=lambda v,n:uniform_filter1d(uniform_filter1d(uniform_filter1d(v,n),n),n)
    G=c+(s-1)*((u(maximum_filter1d(ly,240),20000)-c)/s)
    for it in range(nit):
        x=ly-G; # input sample leaving at output index j entered at j-dl; at time n window covers output indices n+dl-w+1..n+dl
        o=-(dl-w//2)  # centre shift
        P=maximum_filter1d(x,w); P=np.roll(P,o); r=sim(P,s,dec,c)-G
        G=G+r+1.5*u(r,18000)+u(r,144000)*(1/s-2.5)*.7
    return G,r
if __name__=='__main__':
    k=2; a=float(sys.argv[1]); b=float(sys.argv[2]); x,_g=None,None
    k=int(sys.argv[3]); f,A,g,_=K.read(files()[k][0]); st=starts()[k]; i,j=int(a*FS),int(b*FS); y=np.hypot(A[i:j,0].astype(float),A[i:j,1].astype(float)); ly=20*np.log10(np.maximum(y,1)/32767.)
    C=np.load(D+'coll.npz'); t=C['DHO'][0].real; m=(t>st+a+3)&(t<st+b-3); W={'DHO':.5,'GQD':.35,'NAA':.15}
    S=sum(W[c]*20*np.log10(np.abs(C[c][1][m])/C[c][2][m].real) for c in W); t=t[m]
    for cfg in [v.split(',') for v in sys.argv[4:]]:
        s,dec,w,dl=[float(v) for v in cfg]; G,r=inv(ly,s,dec,w,dl); tt=st+a+(np.arange(len(G))+.5)/FS
        q=np.round((tt-t[0]+.5)).astype(int); ok=(q>=0)&(q<len(t)); g1=np.bincount(q[ok],G[ok],len(t))/np.bincount(q[ok],minlength=len(t))
        d=S-g1; dS=np.diff(S); dG=np.diff(g1); print(cfg,'resid it %.4f'%r.std(),'| start-end S %.2f G %.2f'%(np.median(S[-12:])-np.median(S[:12]),np.median(g1[-12:])-np.median(g1[:12])),'rms diff S-G (first/last 12 s) %.3f %.3f'%(d[:12].std(),d[-12:].std()),'std G',round(g1[:12].std(),3),'std S',round(S[:12].std(),3),'corr dS,dG %.2f'%np.corrcoef(dS,dG)[0,1],flush=True)
