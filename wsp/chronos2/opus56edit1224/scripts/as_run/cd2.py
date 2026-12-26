# Step 1: change codes one input column at a time where that lowers the layer's output error on the editing data
import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import play
from safetensors import safe_open
t0=time.time(); Hs,nt=torch.load(S+'/hess.pt'); f=safe_open(play.MODELS['gptq-packed']['packed'],'pt'); o=safe_open(str(play.resolve(play.MODELS['original']['path'])/'model.safetensors'),'pt')
names=[k[:-7] for k in f.keys() if k.endswith('::codes')]; damp,mix,name=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; H2=torch.load(S+'/hess2.pt'); res={}; log=[]
def key(k): return k[:-1]+'q' if k[-2:] in('.k','.v') else k.replace('residual_layer','hidden_layer')
@torch.no_grad()
def solve(k):
    b=f.get_tensor(k+'::codes'); r,c=map(int,f.get_tensor(k+'::shape')); u=torch.stack([b&15,b>>4],1).reshape(r,c).float().cuda()-7; s=f.get_tensor(k+'::scales').cuda().reshape(r,-1).clone(); g=c//s.shape[1]
    W=o.get_tensor(k+'.weight').float().cuda(); H=Hs[key(k)].cuda(); K=H2[k].cuda(); H=(1-mix)*H/H.diagonal().mean()+mix*K/K.diagonal().mean(); d=H.diagonal(); H.diagonal().add_(damp*d.mean()); d=H.diagonal().clone(); u0=u.clone()
    full=lambda:u*s.repeat_interleave(g,1); err=lambda E:((E@H)*E).sum().item(); E=full()-W; e0=err(E); G=E@H; hist=[1.]
    for sweep in range(3):
        Ut=u.T.contiguous(); Gt=G.T.contiguous(); st=s.T.contiguous()          # columns as rows: contiguous access
        for j in range(c):
            sj=st[j//g]; new=(Ut[j]-Gt[j]/(d[j]*sj.clamp_min(1e-12))).round_().clamp_(-7,7); new=torch.where(sj>1e-6,new,Ut[j]); D=(new-Ut[j])*sj; Gt.addr_(H[j],D); Ut[j]=new
        u=Ut.T.contiguous(); G=(full()-W)@H
        for i in range(s.shape[1]):                                             # best scale for the new codes
            z=slice(i*g,i*g+g); C=u[:,z]; den=((C@H[z,z])*C).sum(1); num=(G[:,z]*C).sum(1); ds=torch.where((den>0)&(s[:,i]>1e-6),-num/den.clamp_min(1e-30),0.); ds=ds.clamp(-.3*s[:,i],.3*s[:,i]); s[:,i]+=ds; G+=(C*ds[:,None])@H[z,:]
        hist.append(err(full()-W)/e0)
        if hist[-2]-hist[-1]<.01: break
    I=play.round_weights(W,4); log.append((k,err(I-W)/e0,hist[-1],(u!=u0).float().mean().item(),len(hist)-1)); return u.to(torch.int8).cpu(),s.cpu()
for k in names: res[k]=solve(k)
torch.save(res,S+'/'+name); print('layers',len(res),'%.0fs'%(time.time()-t0)); L=log
def kind(k): return k if 'patch' in k else {'0':'time ','1':'group ','2':'mlp '}[k.split('.')[4]]+k[-2:].strip('.')
import collections; G=collections.defaultdict(list); [G[kind(l[0])].append(l[1:]) for l in L]
print('%-40s int4/gptq  edited/gptq  codes changed'%'output error on editing data'); [print('%-40s %8.2f %10.3f %10.1f%%'%(k,*(np.exp(np.log(np.array(v)[:,:2]).mean(0))),100*np.array(v)[:,2].mean())) for k,v in G.items()]
