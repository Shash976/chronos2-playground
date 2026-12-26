# test set of related series forecast together, held-out datasets only
import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
B=[]; rng=np.random.default_rng(7)
for k in ['PEMS08','bdg-2_panther','covid_mobility','nn5_daily_with_missing','nn5_weekly','uber_tlc_hourly','cdc_fluview_ilinet','monash_m3_other']:
    s=Store(k); h=H[s.f]
    for rep in range(3):
        xs=[];ys=[];g=[]
        for j in range(6):
            i0=int(rng.integers(max(1,s.n-4))); w=[s.get(i) for i in range(i0,min(i0+4,s.n))]; L=min(map(len,w)); 
            if L<h+24 or any(np.isfinite(x[-L:-h][-1024:]).sum()<8 for x in w): continue
            xs+=[x[-L:-h][-1024:] for x in w]; ys+=[x[-h:] for x in w]; g+=[j]*len(w)
        if xs: B.append(dict(x=pad(xs),n=math.ceil(h/16),group=torch.tensor(g),who=[k]*len(xs),y=torch.from_numpy(np.stack(ys)),h=h))
torch.save(B,S+'/pool/grp.pt'); print('group batches',len(B),'series',sum(len(b['x']) for b in B),'datasets',len({b['who'][0] for b in B}))
