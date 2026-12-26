import json,numpy as np
d='weights/gptq/'; n=miss=left=0; worst=0.
for k in json.load(open(d+'manifest.json'))['files']:
    a=np.load(d+k+'__b4.npy'); c=a.shape[1]; w=a.reshape(-1,128 if c%128==0 else c)
    mx=np.abs(w).max(1); s=mx/np.float32(7); q=np.rint(w/s[:,None])
    off=np.abs(w/s[:,None]-q).max(1)>1e-3
    for i in np.flatnonzero(off):
        for t in range(6,0,-1):
            z=mx[i]/np.float32(t); x=w[i]/z
            if np.abs(x-np.rint(x)).max()<1e-3: s[i]=z; q[i]=np.rint(x); break
    q=q.astype(np.float32); e=(q*s[:,None])!=w; n+=w.size; miss+=int(e.sum())
    if e.any(): worst=max(worst,float((np.abs(q*s[:,None]-w)[e]/np.abs(w)[e]).max()))
    r=np.flatnonzero(e.any(1))                       # try the neighbouring float32 scales
    best=e[r].sum(1)
    for to in (np.inf,-np.inf):
        t=np.nextafter(s[r],np.float32(to)); best=np.minimum(best,((q[r]*t[:,None])!=w[r]).sum(1))
    left+=int(best.sum())
print(f'exact: weights {n}, mismatches {miss}, worst relative {worst:.1e}, left after nudging the scale by one float32 step {left}')
