import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import play,pack,pickle
torch.set_float32_matmul_precision('high'); t0=time.time(); m=base_model(); ls=linears(m); O={k:l.weight.detach().cpu().clone() for k,l in ls.items()}
G,_=pack.read(play.MODELS['gptq-packed']['packed']); V={'original':O,'int4':{k:play.round_weights(w,4) for k,w in O.items()},'gptq':G}
res={}
for n,W in V.items():
    setw(ls,W); res[n]={w:evaluate(m,load(w)) for w in('val','seen','new')}
    print(n,flush=True)
    for w in res[n]: print('   ',w,summary(by_dataset(res[n][w]),by_dataset(res['original'][w])),flush=True)
# rewritten units: how much they fire, and what the rewrite injects
setw(ls,O); info={}; F={}
for k in ls:
    if k.endswith('.wo'):
        no,ng=O[k].norm(dim=0),G[k].norm(dim=0); live=O[k.replace('.wo','.wi')].norm(dim=1)>.2*O[k.replace('.wo','.wi')].norm(dim=1).median(); F[k]=(live&(ng>1.5*no)).nonzero()[:,0]
cur={}
def hook(k):
    D=(G[k]-O[k]).cuda(); j=F[k].cuda()
    def f(_,i,o):
        a=i[0].float(); o=o.float(); mk=cur['mask'][:,:a.shape[1],None]; inj=((a[...,j]@D[:,j].T)**2*mk).sum((1,2)); ref=((o**2)*mk).sum((1,2)); allz=((a@D.T)**2*mk).sum((1,2)); fire=((a[...,j]>0).float()*mk).sum((1,2))/mk.sum((1,2))/max(len(j),1)
        cur['r'].append(torch.stack([inj/ref,allz/ref,fire],1))
    return f
pickle.dump(res,open(S+'/base.pkl','wb')); print('scored %.0fs'%(time.time()-t0),flush=True)
hs=[ls[k].register_forward_hook(hook(k)) for k in F if len(F[k])]; rows=[]
with torch.no_grad():
    for w in('seen','new'):
        for b in load(w):
            x=b['x'].cuda(); L=x.shape[1]; P=math.ceil(L/16); xx=torch.nn.functional.pad(~x.isnan(),(P*16-L,0)); mk=torch.cat([xx.reshape(len(x),P,16).any(2),torch.ones(len(x),1+b['n'],dtype=bool,device='cuda')],1).float(); cur.update(mask=mk,r=[])
            with torch.autocast('cuda',torch.float16): out(m,b)
            r=torch.stack(cur['r']); rows+=[(k,*v) for k,v in zip(b['who'],torch.cat([r[:,:,:2].sum(0).sqrt(),r[:,:,2].mean(0,keepdim=True).T],1).cpu().numpy())]
print('units',{k.split('.')[2]:len(v) for k,v in F.items()})
g=by_dataset(res['gptq']['seen']+res['gptq']['new']); i4=by_dataset(res['int4']['seen']+res['int4']['new']); import collections; Z=collections.defaultdict(list); [Z[r[0]].append(r[1:]) for r in rows]; Z={k:np.mean(v,0) for k,v in Z.items()}
print(f"{'dataset':<32}gptq gap int4 gap  injected all-error fire")
for k in sorted(g,key=lambda k:-g[k]['gap']): print(f"{k:<32}{g[k]['gap']:8.3f}{i4[k]['gap']:8.3f}{Z[k][0]:9.3f}{Z[k][1]:9.3f}{Z[k][2]:7.3f}")
rk=lambda x:np.argsort(np.argsort(x)); K=list(g); c=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]; inj=[Z[k][0] for k in K]
print('rank corr of injected error with gap: gptq %.2f int4 %.2f'%(c(inj,[g[k]['gap'] for k in K]),c(inj,[i4[k]['gap'] for k in K])),'fire vs gptq gap %.2f'%c([Z[k][2] for k in K],[g[k]['gap'] for k in K]))
pickle.dump(res,open(S+'/base.pkl','wb')); print('peak GB %.2f'%(torch.cuda.max_memory_allocated()/1e9),'%.0fs'%(time.time()-t0))
