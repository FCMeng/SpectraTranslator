"""Full width at half maximum of isolated bands in the processed spectra (random-split test molecules)."""
import argparse, numpy as np
from scipy.optimize import curve_fit
a=argparse.ArgumentParser(); a.add_argument('--dataset',default='data/processed/qme14s_700/dataset.npz'); a.add_argument('--molecules',type=int,default=2000); a=a.parse_args()
z=np.load(a.dataset,allow_pickle=True); w=z['frequency'].astype(float); rows=np.random.default_rng(42).choice(z['test_idx'],a.molecules,replace=False)
f=lambda x,h,c,g:h/(1+((x-c)/(g/2))**2); H=12
for k in ('ir','raman'):
    out=[]
    for y in z[k][np.sort(rows)].astype(float):
        for i in range(H,len(y)-H):
            s=y[i-H:i+H+1]
            # isolated: a peak above 0.3 whose both sides fall smoothly within +-60 cm-1
            if y[i]<.3 or s.argmax()!=H or (np.diff(s[:H+1])<0).any() or (np.diff(s[H:])>0).any(): continue
            x=w[i-H:i+H+1]
            try: q,_=curve_fit(f,x,s,p0=(y[i],w[i],12))
            except RuntimeError: continue
            r=np.sqrt(np.mean((f(x,*q)-s)**2))/q[0]
            if r<.01: out.append(abs(q[2]))
    o=np.array(out); print(k,'bands',len(o),'median %.2f'%np.median(o),'10-90%% %.2f-%.2f'%tuple(np.quantile(o,[.1,.9])))
# effect of averaging five 1 cm-1 bins on an ideal Lorentzian
for g in (10.,15.):
    r=[]
    for sh in np.linspace(-2.5,2.5,11):
        x=np.arange(-62,63); y=1/(1+((x-sh)/(g/2))**2); X=x.reshape(-1,5).mean(1); Y=y.reshape(-1,5).mean(1); q,_=curve_fit(f,X,Y,p0=(1,0,12)); r.append(abs(q[2]))
    print('ideal width',g,'after averaging %.2f-%.2f'%(min(r),max(r)))
