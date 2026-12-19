import numpy as np,glob,os
from apogee_drp.apred.visit import skyeval as se, skymodel as sm
S=os.environ['SDSSCORE_DIR']
for inst,mjd,fr,lsf,cs in [('apogee-n','61381','58190030','53780015',S+'/apo/summary_files/028XXX/0287XX/confSummary-28747.par'),
                           ('apogee-s','61376','58140029','49060033',S+'/lco/summary_files/10024XXX/100243XX/confSummary-10024384.par')]:
    d=se.load_frame(inst,mjd,fr,lsf,confsummary=cs); clean,_=se.classify_rows(d); cs_=set(clean.tolist())
    print(inst,fr)
    for c in range(3):
        lines=None; out={}
        for t in clean:
            f=d.flux[c,t]; e=d.err[c,t]
            if lines is None:
                med=np.nanmedian(d.flux[c][clean],axis=0); lines=med-np.nanmedian(med)>20*np.nanmedian(np.abs(med-np.nanmedian(med)))
            for dr in (1,2,3,4):
                for s_ in (t-dr,t+dr):
                    if s_ not in cs_ or s_<t: continue
                    g=sm.resample(d.wave[c,t],d.wave[c,s_],d.flux[c,s_])
                    ok=lines&np.isfinite(g)&np.isfinite(f)&(e<1e5)
                    k=np.sum(f[ok]*g[ok])/np.sum(g[ok]**2)
                    v=np.sqrt(np.mean((f[ok]-k*g[ok])**2))/np.sqrt(np.mean(f[ok]**2))
                    key=(dr, t//30==s_//30); out.setdefault(key,[]).append(v)
        print(' chip','abc'[c],'  '.join('d%d %s %.2f%%(n=%d)'%(k[0],'same' if k[1] else 'CROSS',100*np.median(v),len(v)) for k,v in sorted(out.items())))
