"""Continuum of the sky in midplane science frames: level, fiber-to-fiber scatter,
dependence on separation, and sky_apogee vs unassigned fibers, compared with an H=12.5 star."""
import sys,os,numpy as np
from pydl.pydlutils.yanny import yanny
from apogee_drp.apred.visit import skyeval as se
inst,mjd,frame,lsf,cs,tag=sys.argv[1:7]
d=se.load_frame(inst,mjd,frame,lsf,confsummary=cs)
fm=yanny(cs)['FIBERMAP']; ft=np.char.strip(np.asarray(fm['fiberType']).astype(str))
cat=np.char.strip(np.asarray(fm['category']).astype(str)); fid=np.asarray(fm['fiberId']); asg=np.asarray(fm['assigned']); hm=np.asarray(fm['h_mag'],float)
ap=(ft=='APOGEE')&(fid>0)
row=lambda sel: 300-fid[sel]
skyr=row(ap&np.char.startswith(cat,'sky')); unr=row(ap&(asg==0)&~np.char.startswith(cat,'sky'))
sci=ap&(asg==1)&~np.char.startswith(cat,'sky')&np.isfinite(hm)&(hm>11.0)&(hm<14.0)
scir=row(sci); scih=hm[sci]
nb=8; out={}
print(f'{tag}: {len(skyr)} sky_apogee, {len(unr)} unassigned, {len(scir)} science H 11-14')
for c in range(3):
    f=d.flux[c]; e=d.err[c]
    allsky=np.concatenate([skyr,unr])
    med=np.nanmedian(f[allsky],axis=0); base=np.nanmedian(med); mad=np.nanmedian(np.abs(med-base))
    off=(med-base<5*1.4826*mad)&np.isfinite(med)
    off=np.convolve(off.astype(float),np.ones(7),'same')>6.5
    def binned(r):
        o=np.full((len(r),nb),np.nan); L=f.shape[1]//nb
        for k in range(nb):
            s=slice(k*L,(k+1)*L); m=off[s]
            v=f[r][:,s][:,m]; ee=e[r][:,s][:,m]; v=np.where(ee<1e5,v,np.nan)
            o[:,k]=np.nanmedian(v,axis=1)
        return o
    cs_=binned(skyr); cu=binned(unr); csci=binned(scir)
    star125=np.nanmedian(csci*10**(0.4*(scih[:,None]-12.5)),axis=0)   # continuum of an H=12.5 star
    call=np.vstack([cs_,cu]); rows=np.concatenate([skyr,unr])
    lvl=np.nanmedian(call,axis=0)
    # star-contaminated fibers: continuum > median + 5*robust scatter
    sc=1.4826*np.nanmedian(np.abs(call-lvl),axis=0)
    bright=np.nanmedian((call-lvl)/sc,axis=1)>5
    cc=call[~bright]; rr=rows[~bright]
    scat=1.4826*np.nanmedian(np.abs(cc-np.nanmedian(cc,axis=0)),axis=0)
    noise=np.nanmedian(e[rr][:, off],axis=1); L=f.shape[1]//nb; npx=off.sum()/nb
    noise_bin=np.nanmedian(noise)*1.25/np.sqrt(npx)
    # separation dependence
    xy=d.xy[rr]; dist=np.hypot(*(xy[:,None,:]-xy[None,:,:]).transpose(2,0,1)); iu=np.triu_indices(len(rr),1)
    dd=np.nanmedian(np.abs(cc[:,None,:]-cc[None,:,:]),axis=2)[iu]/1.4826/np.sqrt(2)*1.4826  # pairwise
    bins=[0,30,60,100,150,250,400]
    sf=[np.nanmedian(dd[(dist[iu]>=bins[i])&(dist[iu]<bins[i+1])]) for i in range(len(bins)-1)]
    nbsky=bright[:len(skyr)]; nbun=bright[len(skyr):]
    print(f' chip {"abc"[c]}: sky level {np.nanmedian(lvl):.1f}  H=12.5 star {np.nanmedian(star125):.1f}  '
          f'(sky/star {np.nanmedian(lvl/star125):.2f});  fiber scatter {np.nanmedian(scat):.2f} = {np.nanmedian(scat/star125)*100:.1f}% of star '
          f'(noise per bin {noise_bin:.2f});  star-hit fibers: sky {nbsky.sum()}/{len(skyr)}, unassigned {nbun.sum()}/{len(unr)}')
    print(f'   sky_apogee median {np.nanmedian(cs_[~nbsky]):.2f} vs unassigned {np.nanmedian(cu[~nbun]):.2f}   (difference {np.nanmedian(cu[~nbun])-np.nanmedian(cs_[~nbsky]):+.2f} = {(np.nanmedian(cu[~nbun])-np.nanmedian(cs_[~nbsky]))/np.nanmedian(star125)*100:+.1f}% of star)')
    print('   pair |dcont| (as robust sigma) vs separation mm '+'  '.join(f'{bins[i]}-{bins[i+1]}:{sf[i]:.2f}' for i in range(len(sf))))
    out[c]=dict(lvl=lvl,star125=star125,scat=scat,noise_bin=noise_bin,sf=sf,bins=bins,sky=cs_,un=cu,bright=bright)
np.save(f'runs/cont_{tag}.npy',out)
