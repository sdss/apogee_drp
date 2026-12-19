import sys,numpy as np
from pydl.pydlutils.yanny import yanny
from apogee_drp.apred.visit import skyeval as se
for inst,mjd,frame,lsf,cs,tag,allsky in [
  ('apogee-n','60342','47800013','53780015','/apo/summary_files/012XXX/0127XX/confSummary-12712.par','mid_12712',False),
  ('apogee-n','61381','58190030','53780015','/apo/summary_files/028XXX/0287XX/confSummary-28747.par','allsky_28747',True)]:
    import os; cs=os.environ['SDSSCORE_DIR']+cs
    d=se.load_frame(inst,mjd,frame,lsf,confsummary=cs)
    fm=yanny(cs)['FIBERMAP']; ft=np.char.strip(np.asarray(fm['fiberType']).astype(str)); cat=np.char.strip(np.asarray(fm['category']).astype(str))
    fid=np.asarray(fm['fiberId']); asg=np.asarray(fm['assigned']); ap=(ft=='APOGEE')&(fid>0)
    rows=np.unique(300-fid[ap&(np.char.startswith(cat,'sky')|(asg==0))]) if not allsky else np.arange(300)
    se.ROW_SUBSET=rows; clean,_=se.classify_rows(d); r=clean
    print(tag,len(r),'fibers')
    for c in range(3):
        f=d.flux[c]; e=d.err[c]
        med=np.nanmedian(f[r],axis=0); base=np.nanmedian(med); mad=np.nanmedian(np.abs(med-base))
        line=(med-base>5*1.4826*mad); off=np.convolve((~line&np.isfinite(med)).astype(float),np.ones(7),'same')>6.5
        lines=med-base>50*1.4826*mad
        v=np.where((e[r]<1e5)&off,f[r],np.nan); cont=np.nanmedian(v,axis=1)   # whole-chip continuum per fiber
        L=np.nansum(np.where(lines,f[r]-cont[:,None],0),axis=1); k=L/np.nanmedian(L)  # line throughput
        cn=cont/np.nanmedian(cont)
        # continuum after dividing by line throughput
        cn2=cn/k
        same=lambda a: np.array([abs(a[i]-a[i+1]) for i in range(len(r)-1) if r[i+1]-r[i]<=2 and r[i]//30==r[i+1]//30])
        cross=lambda a: np.array([abs(a[i]-a[i+1]) for i in range(len(r)-1) if r[i+1]-r[i]<=2 and r[i]//30!=r[i+1]//30])
        rs=lambda a: 1.4826*np.nanmedian(np.abs(a-np.nanmedian(a)))
        print(f' chip {"abc"[c]}: cont rel scatter {rs(cn)*100:.1f}%  after /k {rs(cn2)*100:.1f}%  corr(cont,k) {np.corrcoef(cn[np.isfinite(cn)&np.isfinite(k)],k[np.isfinite(cn)&np.isfinite(k)])[0,1]:.2f}  '
              f'adjacent-row |d| same block {np.median(same(cn))*100:.1f}%  cross {np.median(cross(cn))*100:.1f}%  random pair {np.median(np.abs(cn[:,None]-cn[None]))*100:.1f}%')
        # per-block median
        b=r//30; print('   block medians', ' '.join(f'{np.nanmedian(cn[b==i]):.2f}' for i in range(10)))
