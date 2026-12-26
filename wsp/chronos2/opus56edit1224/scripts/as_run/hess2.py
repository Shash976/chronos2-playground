# layer input statistics, each token weighted by how strongly that layer's output there moves the final forecast
import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
torch.set_float32_matmul_precision('high'); torch.manual_seed(0); t0=time.time(); m=base_model(); ls=linears(m); Hs={k:torch.zeros(l.in_features,l.in_features,device='cuda') for k,l in ls.items()}; bad=0
for l in (m.input_patch_embedding.hidden_layer,m.input_patch_embedding.residual_layer): l.bias.requires_grad_(True)
def hk(k):
    def f(_,i,o):
        x=i[0].detach()
        def g(G):
            global bad
            w=G.float().square().sum(-1).reshape(-1); s=w.mean()
            if not torch.isfinite(s): bad+=1; return
            if s==0: return
            w=(w/s).clamp(max=20)*s/2**24; j=w>0; a=x.float().reshape(-1,x.shape[-1])[j]*w[j].sqrt()[:,None]; Hs[k].addmm_(a.T,a)
        o.register_hook(g)
    return f
for k,l in ls.items(): l.register_forward_hook(hk(k))
B=load('train_1')[::3]+load('train_2')[::3]
for n,b in enumerate(B):
    with torch.autocast('cuda',torch.float16): o=out(m,b)[0]
    T=b['t'].cuda().float(); sp=(T[:,:,18]-T[:,:,2]).mean((1,2)).clamp_min(.05); L=(o.float()*torch.randn_like(T)).sum((1,2,3))/sp/T[0].numel()**.5; (L.sum()*2**6).backward()
    if n==20: print('20 batches %.0fs peak GB %.2f bad %d'%(time.time()-t0,torch.cuda.max_memory_allocated()/1e9,bad),flush=True)
torch.save({k:v.cpu() for k,v in Hs.items()},S+'/hess2.pt'); print('done %.0fs bad %d zero layers %s'%(time.time()-t0,bad,[k for k,v in Hs.items() if v.diagonal().sum()==0]))
