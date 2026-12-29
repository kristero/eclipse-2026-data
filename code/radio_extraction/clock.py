from coll import *
# fractional receiver-clock drift kappa(t) from DHO, GQD, NAA squared lines, 60-s windows every 30 s
T=[];Kp=[]
for k in range(19):
    z=np.load(D+'res/lin%02d.npz'%k); r=[]
    for c in ('DHO','GQD','NAA'):
        L=z[c]; t=L[:,0].real; F=np.arange(-.06,.06,.0002); s=[];tt=[]
        for a in range(0,max(1,len(t)-29),15):
            sl=slice(a,a+30); E=np.exp(-2j*np.pi*np.outer(F,t[sl])); p=abs(E@L[sl,1])**2+abs(E@L[sl,2])**2; s.append(F[p.argmax()]/2); tt.append(t[sl].mean())
        r.append(np.array(s)/NOMF[c] if False else np.array(s)/{'DHO':23400.,'GQD':22100.,'NAA':24000.}[c])
    r=np.array(r); T+=list(np.array(tt)+float(z['t0'])); Kp.append(r)
Kp=np.concatenate(Kp,1); T=np.array(T); off=np.median(Kp-Kp[1],1); m=np.median(Kp-off[:,None],0)
np.savez(D+'clock.npz',T=T,kappa=m,off=off)
print('offsets between stations (1e-9):',off*1e9,'spread',np.std(Kp-off[:,None]-m,1)*1e9); print(np.round(m*1e9)[::10])
