import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import play,pack,collections
from safetensors import safe_open
torch.set_num_threads(8); A=safe_open(play.MODELS['gptq-packed']['packed'],'pt'); B=safe_open(play.MODELS['GPTQ-packed-56.edit']['packed'],'pt'); O=safe_open(str(play.resolve(play.MODELS['original']['path'])/'model.safetensors'),'pt'); Hs,_=torch.load(S+'/hess.pt'); H2=torch.load(S+'/hess2.pt')
def unp(f,k): b=f.get_tensor(k+'::codes'); r,c=map(int,f.get_tensor(k+'::shape')); return torch.stack([b&15,b>>4],1).reshape(r,c).to(torch.int8)-7,f.get_tensor(k+'::scales').reshape(r,-1)
key=lambda k:k[:-1]+'q' if k[-2:] in('.k','.v') else k.replace('residual_layer','hidden_layer')
def kind(k): return k if 'patch' in k else {'0':'time-attn ','1':'group-attn ','2':'mlp '}[k.split('.')[4]]+k.split('.')[-1]
R=[];tot=collections.Counter();grown=collections.Counter()
for k in [x[:-7] for x in A.keys() if x.endswith('::codes')]:
    (ua,sa),(ub,sb)=unp(A,k),unp(B,k); g=ua.shape[1]//sa.shape[1]; o=O.get_tensor(k+'.weight').float(); wa,wb=(u.float()*s.repeat_interleave(g,1) for u,s in((ua,sa),(ub,sb))); d=(ua.int()-ub.int()).abs(); L=sa>1e-6
    e=lambda w,H:(((w-o)@H)*(w-o)).sum().item(); H=H2[k]; cols=(d>0).float().mean(0).reshape(4,-1).mean(1)
    tot['n']+=d.numel(); tot['1']+=int((d==1).sum()); tot['2+']+=int((d>1).sum()); tot['z0']+=int((ua==0).sum()); tot['z1']+=int((ub==0).sum()); tot['ea']+=(wa-o).norm().item()**2; tot['eb']+=(wb-o).norm().item()**2; tot['o']+=o.norm().item()**2; tot['chg']+=int((d>0).sum()); assert ub.min()>=-7 and ub.max()<=7
    r=(sb[L]/sa[L]-1).abs(); R.append((k,kind(k),(d>0).float().mean().item(),r.median().item(),(sb[L]/sa[L]-1).median().item(),((wb-o).norm()/(wa-o).norm()).item(),e(wb,H)/e(wa,H),*cols.tolist(),(sb[L]>sa[L]).float().mean().item()))
    if k.endswith('.wo') or 'output_layer' in k:
        i=O.get_tensor((k.replace('.wo','.wi') if k.endswith('.wo') else k.replace('output_layer','hidden_layer'))+'.weight').float().norm(dim=1); live=i>.2*i.median() if k.endswith('.wo') else i>.05*i.max(); n=o.norm(dim=0); grown['gptq']+=int((live&(wa.norm(dim=0)>1.5*n)).sum()); grown['edit']+=int((live&(wb.norm(dim=0)>1.5*n)).sum())
n=tot['n']; print('codes changed %.2f%% (%d): one level %.2f%%, more %.2f%%; zeros %.1f%% -> %.1f%%; weight distance from original %.4f -> %.4f'%(100*tot['chg']/n,tot['chg'],100*tot['1']/n,100*tot['2+']/n,100*tot['z0']/n,100*tot['z1']/n,(tot['ea']/tot['o'])**.5,(tot['eb']/tot['o'])**.5)); print('live units grown >1.5x',dict(grown))
G=collections.defaultdict(list); [G[r[1]].append(r[2:]) for r in R]; print('%-40s codes%% scale|%%| scale%% dist  fc-err  q1..q4 of row %%'%'kind')
for k,v in G.items(): v=np.array(v); m=v.mean(0); print('%-40s %5.1f %6.2f %+6.2f %5.2f %6.2f   %s'%(k,100*m[0],100*m[1],100*m[2],m[3],np.exp(np.log(v[:,4]).mean()),(100*m[5:9]).round(1).tolist()))
print('most codes changed',[(r[0].replace('encoder.block.','b'),round(100*r[2],1)) for r in sorted(R,key=lambda r:-r[2])[:8]]); print('largest error cut',[(r[0].replace('encoder.block.','b'),round(r[6],2)) for r in sorted(R,key=lambda r:r[6])[:8]])
by=collections.defaultdict(list); [by[r[0].split('.')[2]].append(r[2]) for r in R if 'block' in r[0]]; print('codes changed by block',{b:round(100*np.mean(v),1) for b,v in sorted(by.items(),key=lambda x:int(x[0]))})
