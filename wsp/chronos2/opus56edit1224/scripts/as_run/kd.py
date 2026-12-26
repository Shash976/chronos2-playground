# Step 2: tune codes and scales of all layers together so the final forecasts match the original's
import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import pickle,argparse
a=argparse.ArgumentParser(); a.add_argument('--init',default='cd.pt'); a.add_argument('--steps',type=int,default=1500); a.add_argument('--lv',type=float,default=2e-3); a.add_argument('--ls',type=float,default=2e-4); a.add_argument('--out',default='kd.pt'); a.add_argument('--every',type=int,default=500); a.add_argument("--seed",type=int,default=0); a.add_argument("--margin",type=float,default=.35); a.add_argument("--b1",type=float,default=.9); a=a.parse_args()
torch.set_float32_matmul_precision('high'); torch.backends.cuda.matmul.allow_tf32=True; t0=time.time(); m=base_model(); ls=linears(m); st=torch.load(S+'/'+a.init); P={}; cur=dict(lr=1.,t=0,bad=0)
class Layer:
    def __init__(p,k,l):
        u,s=st[k]; p.l=l; r,c=u.shape; p.g=c//s.shape[1]; p.sh=(r,-1,p.g); p.s=s.cuda().float(); p.live=(p.s>1e-6)[...,None]; W=l.weight.data.reshape(p.sh); uu=u.cuda().float().reshape(p.sh); p.u0=u
        p.v=torch.minimum(torch.maximum(W/p.s[...,None].clamp_min(1e-12),uu-a.margin),uu+a.margin); p.v=torch.where(p.live,p.v,uu); p.m=torch.zeros_like(p.v,dtype=torch.float16); p.q=torch.zeros_like(p.s); p.ms=torch.zeros_like(p.s); p.qs=torch.zeros_like(p.s); p.n=0; p.put(); l.weight.requires_grad_(True); l.weight.register_post_accumulate_grad_hook(p.step)
    def codes(p): return p.v.round().clamp_(-7,7)
    @torch.no_grad()
    def put(p): p.l.weight.data.copy_((p.codes()*p.s[...,None]).reshape(p.l.weight.shape))
    @torch.no_grad()
    def step(p,w):
        G=w.grad.reshape(p.sh); w.grad=None
        if not torch.isfinite(G.sum()): cur['bad']+=1; return
        gs=(G*p.codes()).sum(-1)*p.s; G=G*p.s[...,None]; e=G.square().mean(-1)
        if e.max()==0: return
        p.n+=1; b1,b2=a.b1,.98; c1,c2=1-b1**p.n,1-b2**p.n; p.q.lerp_(e,1-b2); p.qs.lerp_(gs.square(),1-b2); p.ms.lerp_(gs,1-b1)
        # normalised so the running average fits half precision
        N=(p.q/c2).sqrt().clamp_min(1e-20); p.m.mul_(b1).add_((G/N[...,None]).clamp_(-20,20).to(torch.float16),alpha=1-b1)
        p.v.add_(p.m.float()*p.live,alpha=-a.lv*cur['lr']/c1).clamp_(-7.49,7.49); p.s.mul_(torch.exp(-a.ls*cur['lr']*(p.ms/c1)/((p.qs/c2).sqrt()+1e-20)*p.live[...,0])); p.put()
P={k:Layer(k,l) for k,l in ls.items()}
ref=by_dataset(pickle.load(open(S+'/ref.pkl','rb'))['val']) if os.path.exists(S+'/ref.pkl') else None; V=load('val')
def val(t): r=by_dataset(evaluate(m,V)); ch=sum(int((p.codes().reshape(p.u0.shape).cpu()!=p.u0).sum()) for p in P.values())/119439360; print(f'step {t:5} {time.time()-t0:5.0f}s val {summary(r,ref)} | codes changed {ch:.3%} skipped {cur["bad"]}',flush=True)
def save(): torch.save({k:(p.codes().reshape(p.u0.shape).to(torch.int8).cpu(),p.s.cpu()) for k,p in P.items()},S+'/'+a.out)
a.every>0 and a.init and (val(0) if not os.environ.get('SKIP0') else None); B=sum((load(f'train_{i}') for i in ((1,2,3,4) if a.steps>400 else (1,))),[]); rng=np.random.default_rng(a.seed); order=np.concatenate([rng.permutation(len(B)) for _ in range(a.steps//len(B)+1)])[:a.steps]; run=[]
for t,i in enumerate(order):
    cur['lr']=min(1,(t+1)/50)*(.5*(1+math.cos(math.pi*t/a.steps))); b=B[i]; T=b['t'].cuda(non_blocking=True).float()
    with torch.autocast('cuda',torch.float16): o=out(m,b)[0]
    D=o.float()-T; sp=(T[:,:,18]-T[:,:,2]).mean((1,2)).clamp_min(.05); l=((D.square()+1e-6).sqrt().mean((1,2,3))/sp).mean(); (l*256).backward(); run.append(l.detach())
    if (t+1)%100==0: print(f'   {t+1} loss {torch.stack(run[-100:]).mean():.4f} {time.time()-t0:.0f}s',flush=True)
    if (t+1)%a.every==0 or t+1==a.steps: val(t+1); save()
print('peak GB %.2f'%(torch.cuda.max_memory_allocated()/1e9))
