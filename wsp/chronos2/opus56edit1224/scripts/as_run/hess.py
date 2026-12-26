import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
torch.set_float32_matmul_precision('high'); t0=time.time(); m=base_model(); ls=linears(m)
B=load('train_1')[::3]; Hs={}; nt=0; cur={}
def key(k): return k[:-1]+'q' if k[-2:] in('.k','.v') else k
def hk(k):
    def f(_,i,o):
        a=i[0].float().reshape(-1,i[0].shape[-1]); w=cur['wg'] if '.layer.1.' in k else (cur['wo'] if k.startswith('output_patch') else cur['w']) if not k.startswith('input_patch') else (cur['wc'] if i[0].shape[1]!=cur['n'] else cur['wo'])
        j=w>0; a=a[j]*w[j].sqrt()[:,None]; Hs.setdefault(k,torch.zeros(a.shape[1],a.shape[1],device='cuda')).addmm_(a.T,a)
    return f
for k,l in ls.items():
    if key(k)==k and 'residual' not in k: l.register_forward_hook(hk(k))
with torch.no_grad():
    for b in B:
        x=b['x']; n=b['n']; L=x.shape[1]; P=math.ceil(L/16)
        if P==n: continue
        mk=torch.nn.functional.pad(~x.isnan(),(P*16-L,0)).reshape(len(x),P,16).any(2).float()
        w=1/(mk.sum(1,keepdim=True)+1+n).sqrt(); o1=torch.ones(len(x),n)
        # group attention swaps the first two axes, so its tokens arrive in another order
        full=torch.cat([mk,torch.ones(len(x),1+n)],1)*w; c=lambda z:z.reshape(-1).cuda(); cur.update(w=c(full),wg=c(full.T),wo=c(o1*w),wc=c(mk*w),n=n)
        with torch.autocast('cuda',torch.float16): out(m,b)
        nt+=int((full>0).sum())
torch.save(({k:v.cpu() for k,v in Hs.items()},nt),f'{S}/hess.pt'); print('batches',len(B),'tokens',nt,'%.0fs'%(time.time()-t0))
