import sys; sys.path.insert(0,'.')
from family import *
import csv
# --- family summary
print('SUMMARY over',len(table('old','NAA_GQD')[1]),'baselines (existing 10-s series; 60-s smoothing)'); KEEP={}
for p in PAIRS:
    for src in ('old','w9_110_1.5'):
        T,R=table(src,p); v=np.array([r[1] for r in R]); t=np.array([r[2] for r in R]); w=np.array([r[3] for r in R]); f=FC[p.split('_')[0]]
        # value in a fixed window 18:30:30-18:35:30, free of peak picking
        m=(T>H('18:30:30'))&(T<H('18:35:30')); fx=np.array([r[4][m].mean() for r in R])
        print(p,src,'peak: median %+.1f mean %+.1f sd %.1f range %+.1f..%+.1f deg | fixed window 18:30:30-18:35:30: median %+.1f sd %.1f range %+.1f..%+.1f | time median %s range %s-%s | FWHM median %.1f range %.1f-%.1f'%(np.median(v),v.mean(),v.std(),v.min(),v.max(),np.median(fx),fx.std(),fx.min(),fx.max(),hms(np.median(t)),hms(t.min()),hms(t.max()),np.nanmedian(w),np.nanmin(w),np.nanmax(w)))
        KEEP[p,src]=(T,R)
# --- onset, half-maximum times for the median-like baselines
for p in ('NAA_GQD','DHO_NAA'):
    T,R=KEEP[p,'old']; sg=-1 if p=='NAA_GQD' else 1
    d=old(p,'B')[1][:len(T)]; best=[]
    for hi in ('18:26','18:28','18:30'):
        for lo in ('17:35','17:50','18:00'):
            m=(T>H(lo))&(T<H(hi)); c=[]
            for tb in np.arange(H('18:12'),H('18:24'),10.):
                X=np.c_[np.ones(m.sum()),(T[m]-5000)/600,np.maximum(T[m]-tb,0)/600]; q,_,_,_=np.linalg.lstsq(X,d[m],rcond=None); e=d[m]-X@q; c.append((e@e,tb))
            best.append(min(c)[1])
    print(p,'onset (kink of two straight lines): median %s, range %s-%s'%(hms(np.median(best)),hms(min(best)),hms(max(best))))
    hl=[];hu=[]
    for n,v,t,w,r in R:
        g=np.arange(H('18:12'),H('18:56'),5.); y=np.array([np.sum(r*np.exp(-.5*((T-q)/60)**2))/np.sum(np.exp(-.5*((T-q)/60)**2)) for q in g])*sg; i=abs(g-t).argmin(); h=y[i]/2; l=i
        while l>0 and y[l]>h: l-=1
        u=i
        while u<len(g)-1 and y[u]>h: u+=1
        hl.append(g[l]); hu.append(g[u])
    print('   half-depth times: %s (%s-%s) and %s (%s-%s)'%(hms(np.median(hl)),hms(min(hl)),hms(max(hl)),hms(np.median(hu)),hms(min(hu)),hms(max(hu))))
# --- effective number of independent 10-s points
def neff(d,T):
    r=d-np.array([np.polyval(np.polyfit(T[abs(T-q)<200]-q,d[abs(T-q)<200],2),0) for q in T]); a=[np.mean(r[:len(r)-k]*r[k:])/np.mean(r*r) for k in range(1,6)]; return r.std(),1+2*max(0,sum(a[:3])),a[:3]
# --- table
rows=[]; ST_={}
sl={}; 
for p in PAIRS:
    T,d=old(p,'B'); m=(T>H('17:25'))&(T<H('18:15')); sl[p]=np.polyfit(T[m]-5500,d[m],1); s,nf,a=neff(d,T); ST_[p]=(s,nf); print(p,'10-s scatter %.2f deg, variance inflation from correlation %.2f'%(s,nf),'slope removed %.5f deg/s'%sl[p][0])
base={p:np.mean([old(p,'B')[1][:len(KEEP[p,'old'][0])]-r[4] for r in KEEP[p,'old'][1]],0) for p in PAIRS}
hdr=['utc_centre','sec_after_1700','run']
for p in PAIRS: hdr+=[p+'_deg',p+'_stat_err',p+'_check_deg',p+'_bump_deg',p+'_bump_min',p+'_bump_max',p+'_bump_sd_baseline']
for run,(a,b) in (('B',(H('17:25'),H('19:07:15'))),('C',(H('19:10'),H('20:07:10')))):
    cen=np.arange(np.ceil(a/150)*150,b,150.); chk={p:diff(mine('w9_110_1.5',run),p)[:2] for p in PAIRS}; sh={}
    for p in PAIRS:
        T,d=old(p,run); t,x=chk[p]; 
        # the independent series has another nominal slope: remove constant + line difference to the existing one
        q=np.polyfit(t-5500,x-np.interp(t,T,d),1); chk[p]=(t,x-np.polyval(q,t-5500))
    for c in cen:
        lo,hi=max(c-75,a-20),min(c+75,b); row=['%s'%hms(c),'%d'%c,run]; ok=True
        for p in PAIRS:
            T,d=old(p,run); m=(T>=lo)&(T<hi); 
            if m.sum()<7: ok=False; break
            y=d-sl[p][0]*(T-5500); y0=sl[p][1] if run=='B' else np.mean(y[(T<H('19:12:30'))]); y=y-y0
            fit=np.polyfit(T[m]-c,y[m],1); val=fit[1]; n=m.sum(); e=np.hypot((y[m]-np.polyval(fit,T[m]-c)).std()*np.sqrt(n/(n-2.))*np.sqrt(ST_[p][1]/n),.3)
            t,x=chk[p]; mm=(t>=lo)&(t<hi); z=np.polyfit(t[mm]-c,x[mm]-sl[p][0]*(t[mm]-5500)-y0,1)[1]
            row+=['%.2f'%val,'%.2f'%e,'%.2f'%z]
            if run=='B':
                TT,R=KEEP[p,'old']; k=(TT>=lo)&(TT<hi); vv=np.array([np.polyfit(TT[k]-c,r[4][k],1)[1] for r in R]); row+=['%.2f'%vv.mean(),'%.2f'%vv.min(),'%.2f'%vv.max(),'%.2f'%vv.std()]
            else: row+=['','','','']
        if ok: rows.append(row)
with open('phase_table.csv','w') as f:
    f.write('# Phase differences at Arguedas, 12 Aug 2026. X_Y = phi_X - (f_X/f_Y) phi_Y in degrees at f_X; NAA=Cutler 24.0 kHz, GQD=Skelton 22.1 kHz, DHO=DHO38 23.4 kHz. NEGATIVE = X arrives later. 1 us = 8.64 deg (NAA) or 8.424 deg (DHO).\n')
    f.write('# *_deg: 2.5-min local value of the existing 10-s series minus the straight line fitted to 17:25-18:15 (same slope in run C; run C has its OWN unknown constant, here set to 0 at 19:10-19:12:30). *_stat_err: 1 sigma, scatter with correlation plus 0.3 deg floor. *_check_deg: my independent squared-line analysis, constant+line matched to the existing series.\n')
    f.write('# *_bump_deg: mean residual over 14 baselines; _min/_max extremes; _sd standard deviation over the baselines (baseline uncertainty, common to neighbouring rows). Absolute constant and linear trend are not measurable.\n')
    w=csv.writer(f); w.writerow(hdr); w.writerows(rows)
print(len(rows),'rows')
for r in rows: print(r[0],r[2],' | '.join('%7s +-%s chk %7s bump %6s [%6s,%6s]'%tuple(r[3+7*i:3+7*i+6]) for i in range(3)))
Z=[(float(r[3+7*i])-float(r[5+7*i])) for r in rows if r[2]=='B' for i in (0,)]; print('rms check-existing NAA_GQD run B %.2f'%np.std(Z))
