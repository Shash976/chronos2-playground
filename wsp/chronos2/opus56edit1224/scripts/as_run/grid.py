import json,numpy as np,collections
d='weights/gptq/'
m=json.load(open(d+'manifest.json'))['files']
tot=0; hist=collections.Counter(); rows=[]
for k in m:
    a=np.load(d+k+'__b4.npy'); r,c=a.shape
    g=128 if c%128==0 else c
    w=a.reshape(-1,g).astype(np.float64); tot+=a.size
    mx=np.abs(w).max(1)
    # recover scale: find q in 1..7 with max = q*s so that all w/s are integers
    best=np.full(len(w),np.inf); s=np.ones(len(w)); qm=np.zeros(len(w),int)
    for q in range(7,0,-1):
        cand=np.where(mx>0,mx/q,1)
        e=np.abs(w/cand[:,None]-np.round(w/cand[:,None])).max(1)
        t=(e<1e-3)&(best>1e-3)
        best[t]=e[t]; s[t]=cand[t]; qm[t]=q
    codes=np.round(w/s[:,None]).astype(int)
    for v,n in zip(*np.unique(codes,return_counts=True)): hist[int(v)]+=int(n)
    f16=np.mean(s.astype(np.float16).astype(np.float64)==s)
    rows.append((k,g,len(w),int((best>1e-3).sum()),int((mx==0).sum()),collections.Counter(qm.tolist()),f16))
print('weights',tot,'groups',sum(r[2] for r in rows))
print('groups off-grid',sum(r[3] for r in rows),'all-zero groups',sum(r[4] for r in rows))
q=collections.Counter(); [q.update(r[5]) for r in rows]; print('largest |code| per group',dict(q))
print('scale exactly float16: min over layers',min(r[6] for r in rows))
n=sum(hist.values()); print({v:round(100*hist[v]/n,2) for v in sorted(hist)})
p=np.array([hist[v]/n for v in sorted(hist)]);print('entropy bits',-(p*np.log2(p)).sum())
print('group sizes',collections.Counter(r[1] for r in rows)); print([ (r[0],r[1]) for r in rows if r[1]!=128])
G=sum(r[2] for r in rows); print('packed MB: codes',tot*4/8/1e6,'scales16',G*2/1e6,'fp32',tot*4/1e6)
