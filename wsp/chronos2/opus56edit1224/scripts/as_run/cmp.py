import sys,os,collections
sys.path.insert(0,'/home/x-sgoel6/ba/tsfm-quantization/playground')
import torch, numpy as np, play
S='/tmp/claude-1000/s/441771237188/scratchpad/'
m=play.Model(False,8); O=m.original; Q=m._weights('gptq'); R=play.round_weights
def kind(k):
    if 'patch' in k: return k
    p=k.split('.'); return {'0':'time attn ','1':'group attn ','2':'mlp '}[p[4]]+p[-1]
rows=[];pack=[];exact=0;first=[];later=[]
tot=collections.Counter()
for k,o in O.items():
    q=Q[k]; r=R(o,4); n,c=o.shape; g=128 if c%128==0 else c
    og=o.reshape(-1,g).double(); qg=q.reshape(-1,g); rg=r.reshape(-1,g).double()
    s=(qg.abs().amax(1)/7)
    e=(qg/s[:,None]); 
    # correct the few groups whose largest code is below 7
    codes=e.round()
    bad=(e-codes).abs().amax(1)>1e-3
    for i in bad.nonzero()[:,0].tolist():
        for t in range(6,0,-1):
            z=qg[i].abs().max()/t; x=qg[i]/z
            if (x-x.round()).abs().max()<1e-3: s[i]=z; codes[i]=x.round(); break
    exact+=int(((codes*s[:,None])==qg).sum())
    tot['n']+=o.numel()
    pack.append((codes.numpy().astype(np.int8),s.numpy()))
    d=(qg.double()-og); near=torch.clamp((og/s[:,None].double()).round(),-7,7)
    clip=og.abs()>7.5*s[:,None].double()
    tot['same']+=int((near==codes).sum()); tot['off1']+=int(((near-codes).abs()==1).sum()); tot['off2']+=int(((near-codes).abs()>=2).sum())
    tot['clip']+=int(clip.sum()); tot['zero_o']+=int((o==0).sum()); tot['zero_q']+=int((q==0).sum()); tot['zero_r']+=int((r==0).sum())
    tot['sign']+=int(((q*o)<0).sum())
    # scale vs int4 scale, first group of each row vs later ones
    rs=rg.abs().amax(1)/7; ratio=(s.double()/rs).reshape(n,-1)
    first.append((ratio[:,0]-1).abs().lt(2e-3).float().mean().item())
    if ratio.shape[1]>1: later.append((ratio[:,1:]-1).abs().lt(2e-3).float().mean().item())
    rel=lambda a:(a.double()-o.double()).norm().item()/o.double().norm().item()
    cos=torch.nn.functional.cosine_similarity(q.flatten().double(),o.flatten().double(),0).item()
    so=torch.linalg.svdvals(o.double()); sd=torch.linalg.svdvals((q-o).double()); 
    er=lambda x:((x**2).sum()**2/(x**4).sum()).item()
    zc=(q.abs().amax(0)==0); cn=o.double().norm(dim=0); med=cn[~zc].median().item()
    rows.append(dict(k=k,kind=kind(k),gptq=rel(q),int4=rel(r),cos=cos,std=o.std().item(),mx=o.abs().max().item(),nq=(q.norm()/o.norm()).item(),
        zc=int(zc.sum()),zcn=(cn[zc].max().item()/med if zc.any() else 0),zcm=(cn[zc].median().item()/med if zc.any() else 0),rank=er(so),smax=(sd[0]/so[0]).item(),E=o.double().norm().item()**2,D=(q-o).double().norm().item()**2,DR=(r-o).double().norm().item()**2))
n=tot['n']; print('weights',n)
print('overall relative change  gptq %.4f  int4 %.4f'%((sum(r['D'] for r in rows)/sum(r['E'] for r in rows))**.5,(sum(r['DR'] for r in rows)/sum(r['E'] for r in rows))**.5))
for a in('same','off1','off2','clip','sign','zero_o','zero_r','zero_q'): print(f"  {a:<8}{tot[a]/n:.3%}")
print('scale equals int4 scale: first group in row %.3f, later groups %.3f'%(np.mean(first),np.mean(later)))
print('%-40s %6s %6s %6s %7s %7s %6s %7s %7s'%('kind','gptq','int4','cos','std','max','norm','effrank','|D|2/|W|2'))
by=collections.OrderedDict()
for r in rows: by.setdefault(r['kind'],[]).append(r)
for t,x in by.items():
    f=lambda a:np.mean([y[a] for y in x]); print('%-40s %6.3f %6.3f %6.4f %7.4f %7.2f %6.3f %7.1f %7.4f'%(t,f('gptq'),f('int4'),f('cos'),f('std'),max(y['mx'] for y in x),f('nq'),f('rank'),f('smax')))
print('most / least changed'); z=sorted(rows,key=lambda r:-r['gptq']); [print('  %-42s gptq %.3f int4 %.3f'%(r['k'],r['gptq'],r['int4'])) for r in z[:6]+z[-4:]]
print('zeroed columns: norm in the original relative to a typical kept column (median, max)')
[print('  %-42s %5d  %.4f  %.4f'%(r['k'],r['zc'],r['zcm'],r['zcn'])) for r in rows if r['zc']]
# real packing
print('bit-exact after pack/unpack: %d of %d'%(exact,n))
C=np.concatenate([a.ravel() for a,_ in pack])+7; C=C.astype(np.uint8); assert C.size%2==0
b=(C[0::2]|(C[1::2]<<4)); sc=np.concatenate([a for _,a in pack]).astype(np.float32)
names={k+'.weight' for k in O}; rest=np.concatenate([p.detach().numpy().ravel() for k,p in m.pipe.model.named_parameters() if k not in names]).astype(np.float32)
u=np.empty(C.size,np.uint8); u[0::2]=b&15; u[1::2]=b>>4; assert (u==C).all()
f=S+'packed.bin'
with open(f,'wb') as h: [h.write(a.tobytes()) for a in(b,sc,rest)]
print('packed bytes: codes',b.nbytes,'scales',sc.nbytes,'unquantized',rest.nbytes,'file',os.path.getsize(f),'original',(n+rest.size)*4,'ratio %.2f'%((n+rest.size)*4/os.path.getsize(f)),'bits/weight %.3f'%(8*(b.nbytes+sc.nbytes)/n))
os.remove(f)
