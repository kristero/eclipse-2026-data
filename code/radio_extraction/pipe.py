from msk import *
def soft(ck,tk,bl=10.):
    """block-wise ML amplitude (bits marginalised) and soft bits from the real parts"""
    r=ck.real; n=max(1,int(round((tk[-1]-tk[0])/bl))); ed=np.linspace(0,len(r),n+1).astype(int); a=np.empty(len(r),np.float32); snr=[]
    for i,j in zip(ed[:-1],ed[1:]):
        q=r[i:j]; lim=4*np.median(np.abs(q)); q=np.clip(q,-lim,lim); m2=np.mean(q*q); mu=np.mean(np.abs(q))
        for _ in range(60): s2=max(m2-mu*mu,1e-3*m2); mu=np.mean(q*np.tanh(mu*q/s2))
        a[i:j]=np.tanh(mu*r[i:j]/s2); snr.append(mu*mu/s2)
    return a,np.array(snr)
def process(x,kfile,chans,nit=(4,2),step=1.0,chunk=30.,verbose=False,t0=None,W=None,refit=True):
    """chans: dict name->true frequency. Returns dict of 1 s sums num, den, plus noise statistics and trackers."""
    n=len(x); T0=time.time()
    if W is None: W=White(kfile,n,chunk); 
    ed=np.round(np.arange(0,int(n/FS/step)+1)*step*FS).astype(int); out={}
    V=None; S={c:np.zeros(1) for c in chans}; tot=np.zeros(n,np.complex64)
    for it in range(len(nit)):
        W.fit(x-tot,nit[it]) if (it==0 or refit) else None
        if it==0: V=W.match(W.filt(x)); ex=None
        else: ex=W.filt(x-tot)
        new=np.zeros(n,np.complex64)
        for c,f in chans.items():
            fc=f+off(f)
            e=W.filt(x) if False else None
            if it==0: Vc=V; ec=None
            else: ec=ex+W.filt(S[c]); Vc=W.match(ec)
            clk=None if t0 is None else Clock(t0,n,f); L=lines(Vc,n,fc,clk=clk); tr=Track(L,fc,clk=clk); kk,tk,ck=symbols(Vc,tr); a,snr=soft(ck,tk)
            hard=np.sign(a); hard[hard==0]=1
            uh=wave(n,tr,kk,hard); fh=W.filt(uh)
            if ec is None: ec=W.filt(x)
            us=wave(n,tr,kk,a); fs_=W.filt(us)
            num=W.w*fs_.conj()*ec; den=W.w*np.abs(fh)**2
            N,Dn=blocks(num,den,ed)
            # amplitude and phase smoothed over 9 s for the cancellation waveform
            sm=lambda z:np.convolve(np.pad(z,4,mode='edge'),np.ones(9)/9,'valid')
            A=sm(N)/sm(Dn); tc=(ed[:-1]+ed[1:])/2/FS; m=np.arange(n)/FS
            Am=(np.interp(m,tc,A.real)+1j*np.interp(m,tc,A.imag)).astype(np.complex64)
            est=Am*us; new+=est; S[c]=est
            if it==len(nit)-1:
                # square-law statistics per second: E[c^2]=beta A^2 G^2 needs no bit decisions
                q0=np.arange(-61,62)/FS; p2=np.where(np.abs(q0)<tr.T,np.cos(np.pi*q0/2/tr.T)**2,0).astype(np.float32); Gk=ss.oaconvolve(den.astype(np.float32),p2,mode='same')[np.clip(np.round(tk*FS).astype(int),0,n-1)]
                bi=np.clip((tk/step).astype(int),0,len(ed)-2); nb=len(ed)-1; C2=np.bincount(bi,(ck**2).real,nb)+1j*np.bincount(bi,(ck**2).imag,nb); G2=np.bincount(bi,Gk**2,nb); P2=np.bincount(bi,np.abs(ck)**2,nb)
                # noise: variance of the quadrature sums predicted by the residual
                _,Q=blocks(num,W.w**2*np.abs(fh)**2*np.abs(ec-W.filt(est))**2,ed)
                out[c]=dict(C2=C2,G2=G2,P2=P2,N=N,D=Dn,Q=Q,snr=snr,pt=tr.pt,th=np.interp(tc,tr.t,tr.th),t=tc,cknum=len(kk),pe=np.mean((1-np.abs(a))/2),im=ck.imag.std()/np.abs(ck.real).mean())
            if verbose: print(it,c,'snr/bit(dB) %.1f'%(10*np.log10(np.median(snr))),'soft BER %.4f'%np.mean((1-np.abs(a))/2),'A med %.2f'%np.median(np.abs(N/Dn)),'eta %.2e'%(ETA0+tr.pt[0]/2/np.pi/R0),round(time.time()-T0,1),flush=True)
        tot=new
    rs=np.abs(W.filt(x-tot))**2; out['_ev']=np.array([np.median(rs[i:j][W.w[i:j]>np.quantile(W.w[i:j],.6)]) for i,j in zip(ed[:-1],ed[1:])])
    out['_v']=np.array(W.v); out['_h']=np.array(W.h); out['_ed']=ed
    return out,W,S,tot
