import numpy as np
from doppler import cannon
ms=cannon.models
sel={'sun':(5772,4.44,0.0),'kgiant':(4500,2.5,0.0),'mgiant':(3600,1.0,0.0),'mdwarf':(3500,4.8,0.0)}
out={}
for k,p in sel.items():
    s=ms(list(p)); w=np.asarray(s.wave); f=np.asarray(s.flux)
    g=(w>15000)&(w<17100); out['wave']=w[g]; out[k]=f[g].astype(np.float32)
    print(k, s.wavevac, np.nanmin(f[g]), np.nanmedian(f[g]))
np.savez_compressed('code2/data/skylines/continuum_templates.npz',**out)
