import numpy as np, glob, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from apogee_drp.apred.visit import skyeval as se
from apogee_drp.apred.visit.skyeval_plots import table
import os
SC=os.environ['SDSSCORE_DIR']
# 1. summary bars
runs=[('APO 61381 exp 30','runs/apo_58190030.npy'),('APO 61381 exp 33','runs/apo_58190033.npy'),('APO 60231 (2023)','runs/apo_46690029.npy')]
if os.path.exists('runs/lco3_58140029.npy'): runs.append(('LCO 61376','runs/lco3_58140029.npy'))
fig,axes=plt.subplots(1,3,figsize=(15,4.2),sharey=True)
w=0.38
for c,ch in enumerate('abc'):
    ax=axes[c]
    for k,(nm,f) in enumerate(runs):
        tab=table(np.load(f,allow_pickle=True).item())
        p=100*tab['production'][ch]['line_frac']; h=100*tab['emp10_lsfcorr'][ch]['line_frac']
        ax.bar(k-w/2,p,w,color='#888780',label='production' if k==0 else None)
        ax.bar(k+w/2,h,w,color='#1D9E75',label='hybrid (10 rows + LSF corr.)' if k==0 else None)
        ax.text(k+w/2,h+0.05,f'{100*(h/p-1):+.0f}%',ha='center',fontsize=9)
    ax.set_xticks(range(len(runs))); ax.set_xticklabels([r[0] for r in runs],rotation=20,fontsize=9)
    ax.set_title(f'chip {ch}'); ax.grid(axis='y',alpha=.3)
axes[0].set_ylabel('sky-line residual, % of line flux\n(median over targets, real sky layouts)')
axes[0].legend(fontsize=9,loc='upper left')
fig.tight_layout(); fig.savefig('plots2/compare_summary.png',dpi=110)
# 2. example spectra
CS=glob.glob(SC+'/apo/summary_files/028XXX/0287XX/confSummary-28747.par')[0]
d=se.load_frame('apogee-n','61381','58190030','53780015',confsummary=CS)
se.LINELIST='data+/scratch/general/nfs1/u0914350/skysub/code2/data/skylines/airglow.txt'
clean,usable=se.classify_rows(d)
lay=se.real_layouts([SC+'/apo/summary_files/028XXX/0287XX/confSummary-28742.par'],usable)[0][1]
targets=np.setdiff1d(clean,lay)
tsel=targets[[len(targets)//4, 3*len(targets)//4]]
ctx={'linelist':se.LINELIST}
P=se.METHODS['production'](d,lay,tsel,ctx); H=se.METHODS['emp10_lsfcorr'](d,lay,tsel,ctx)
wins=[]
for c in range(3):
    m=np.nanmedian(d.flux[c][clean],axis=0); m=np.nan_to_num(m-np.nanmedian(m))
    k=np.convolve(m,np.ones(120),'same'); k[:80]=0; k[-80:]=0
    ctr=int(np.argmax(k)); wins.append((c,(ctr-60,ctr+60)))
fig,axes=plt.subplots(len(tsel)*2,3,figsize=(16,9),gridspec_kw={'height_ratios':[1.2,1]*len(tsel)})
for i,t in enumerate(tsel):
    for j,(c,(lo,hi)) in enumerate(wins):
        x=d.wave[c,t,lo:hi]; f=d.flux[c,t,lo:hi]; e=d.err[c,t,lo:hi]
        bad=(d.mask[c,t,lo:hi]&16639)>0
        bad|=(e>1e5)|~np.isfinite(e)
        e=np.where(bad,np.nan,e)
        ax=axes[2*i,j]; ax.plot(x,np.where(bad,np.nan,f),color='k',lw=0.8)
        ax.set_title(f'detector row {t}, chip {"abc"[c]}: sky spectrum'); ax.set_ylabel('counts')
        ax=axes[2*i+1,j]
        rp=np.where(bad,np.nan,f-P[c,i,lo:hi]); rh=np.where(bad,np.nan,f-H[c,i,lo:hi])
        ax.fill_between(x,-e,e,color='#378ADD',alpha=0.18,label='±1σ noise')
        ax.plot(x,rp,color='#888780',lw=1.1,label='production')
        ax.plot(x,rh,color='#1D9E75',lw=1.1,label='hybrid')
        ax.axhline(0,color='k',lw=0.4); ax.set_ylabel('data − sky')
        lim=1.15*np.nanmax(np.abs(np.concatenate([rp,rh,e])))
        ax.set_ylim(-lim,lim); ax.set_title('residual after sky subtraction',fontsize=10)
        if i==0 and j==0: ax.legend(fontsize=8,ncol=3,loc='lower left')
for ax in axes[-1]: ax.set_xlabel('wavelength (Å)')
fig.tight_layout(); fig.savefig('plots2/compare_spectra.png',dpi=110)
print('targets',tsel,'nsky',len(lay))
