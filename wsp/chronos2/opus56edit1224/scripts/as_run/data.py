import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 0); what=sys.argv[1]; st=stores(); t0=time.time()
low={'A','Q','M','W'}
def aug(x):
    u=rng.random()
    if u<.08: x=np.nancumsum(x-np.nanmin(x)) if np.isfinite(x).any() else x
    elif u<.14: x=np.nancumsum(x-np.nanmean(x)) if np.isfinite(x).any() else x
    elif u<.18: x=x*np.exp(np.linspace(0,rng.uniform(.5,4),len(x)))
    elif u<.21 and np.isfinite(x).any(): x=np.where(x>np.nanquantile(x,.7),x,0*x)
    return x.astype(np.float32)
def ok(x): return np.isfinite(x).sum()>=8
if what=='train':
    N=int(sys.argv[3]); budget=1800; names=[k for k,s in st.items() if 'train' in s.split]; B=[]
    med={k:np.median([len(st[k].get(i)) for i in st[k].split['train'][:9]]) for k in names}
    while len(B)<N:
        m=int(np.exp(rng.uniform(np.log(32),np.log(8192)))); 
        n=int(rng.choice([1,1,2,3,3]) if m<200 else rng.choice([1,2,3,3,3,8,16,30,45]))
        cand=[k for k in names if med[k]>=m*.6 and (n<=3 or st[k].f not in low)]
        if not cand: continue
        size=int(np.clip(budget//(math.ceil(m/16)+1+n),1,64)); grouped=rng.random()<.15; xs=[];g=[];who=[];tries=0
        while len(xs)<size and tries<500:
            tries+=1; k=str(rng.choice(cand)); s=st[k]; tr=s.split['train']
            if grouped:
                c=min(int(rng.integers(2,7)),len(tr)); i=np.sort(tr)[(rng.integers(len(tr))+np.arange(c))%len(tr)]; ser=[s.get(j) for j in i]; L=min(map(len,ser)); e=int(rng.integers(min(L,max(24,min(L,m)//2)),L+1)); w=[x[max(0,e-m):e] for x in ser]
                if all(ok(x) for x in w) : xs+=w; g+=[len(who)]*len(w); who.append(k)
            else:
                x=s.get(rng.choice(tr)); L=len(x); e=int(rng.integers(min(L,max(24,min(L,m)//2)),L+1)); x=x[max(0,e-m):e]
                if ok(x): xs.append(aug(x)); who.append(k)
        if xs: B.append(dict(x=pad(xs),n=n,group=torch.tensor(g) if grouped else None,who=who))
    torch.save(B,f'{S}/pool/train_{sys.argv[2]}.pt')
    print('train batches',len(B),'series',sum(len(b['x']) for b in B),'grouped',sum(b['group'] is not None for b in B),'%.0fs'%(time.time()-t0))
else:
    cap={'val':14,'seen':24,'new':90}[what]; R=[]
    for k,s in st.items():
        if what not in s.split: continue
        h=H[s.f]
        for j,i in enumerate(s.split[what][:cap]):
            x=s.get(i); hh=h*10 if (s.f in 'HT' and j%3==2 and len(x)>4*h*10) else h
            if len(x)<=hh+16: continue
            c=x[:-hh][-8192:]
            if ok(c): R.append((k,c,x[-hh:],hh))
    B=[]
    for hh in sorted({r[3] for r in R}):
        q=sorted([r for r in R if r[3]==hh],key=lambda r:len(r[1])); n=math.ceil(hh/16); i=0
        while i<len(q):
            j=i+1
            while j<len(q) and j-i<64 and (math.ceil(len(q[j][1])/16)+1+n)*(j-i+1)<=6000: j+=1
            B.append(dict(x=pad([r[1] for r in q[i:j]]),n=n,group=None,who=[r[0] for r in q[i:j]],y=torch.from_numpy(np.stack([r[2] for r in q[i:j]])),h=hh)); i=j
    torch.save(B,f'{S}/pool/{what}.pt'); print(what,'windows',len(R),'batches',len(B),'datasets',len({r[0] for r in R}),'%.0fs'%(time.time()-t0))
