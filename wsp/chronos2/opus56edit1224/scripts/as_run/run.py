import sys; sys.path.insert(0,'.')
import numpy as np,torch,pack,play,collections
from safetensors import safe_open
torch.set_num_threads(10); f='weights/gptq-packed/model.safetensors'
F=safe_open(str(play.resolve(play.MODELS['original']['path'])/'model.safetensors'),'pt'); P=safe_open(f,'pt'); W,_=pack.read(f)
T=collections.Counter(); N=collections.Counter(); cols=[]; tot2=tot4=0; r447=[]
def pre(k):  # weights that feed the hidden units of an MLP-like layer
    return k.replace('.wo','.wi') if k.endswith('.wo') else k.replace('output_layer','hidden_layer') if 'patch' in k and 'output_layer' in k else None
for k,q in W.items():
    o=F.get_tensor(k+'.weight').float(); s=P.get_tensor(k+'::scales'); r,c=o.shape; g=c//(len(s)//r); st=s.reshape(r,-1).repeat_interleave(g,1).clamp_min(1e-12)
    a=((q-o)/st).abs(); m2=a>2; m4=a>4; t=k if 'patch' in k else ('mlp.'+k[-2:] if 'mlp' in k else ('group ' if '.layer.1.' in k else 'time ')+k[-1])
    T[t]+=int(m4.sum()); N[t]+=int(m2.sum()); tot2+=int(m2.sum()); tot4+=int(m4.sum())
    if pre(k):
        no=o.norm(dim=0); nq=q.norm(dim=0); med=no[no>no.median()*.2].median(); win=F.get_tensor(pre(k)+'.weight').float().norm(dim=1); wm=win[win>win.max()*.05].median(); eb=(q-o).norm(dim=0)
        ri=play.round_weights(o,4).norm(dim=0)
        live=win>.2*wm; x=eb/med
        for j in range(c): 
            if live[j] and (x[j]>.6 or nq[j]>1.5*no[j]) : cols.append((x[j].item(),k,j,no[j].item()/med.item(),nq[j].item()/med.item(),ri[j].item()/med.item(),win[j].item()/wm.item(),int(m4[:,j].sum()),int(m2[:,j].sum())))
        E=(q-o).pow(2); ce=E.sum(0).sort(descending=True).values; n4=m4.sum(0); 
        print(f"{k:<40} live {int(live.sum()):4}/{c} moved>4 steps {int(m4.sum()):5} in {int((n4>0).sum()):4} columns (dead-unit columns {int(((n4>0)&~live).sum())}); top 1% columns hold {ce[:c//100].sum()/E.sum():.0%} of change; live units grown >1.5x: gptq {int((live&(nq>1.5*no)).sum())} int4 {int((live&(ri>1.5*no)).sum())}, >3x: {int((live&(nq>3*no)).sum())}")
        if '.wo' in k: r447.append((k.split('.')[2],(o[447].norm()/o.norm(dim=1).median()).item(),((q-o)[447].norm()/o[447].norm()).item(),o[447].abs().max().item()/o.std().item()))
print('moved >2 steps',tot2,'>4 steps',tot4); print('by layer type >4:',T.most_common(8)); print('>2:',N.most_common(8))
print('row 447 (block, norm vs median row, relative change)',[(b,round(x,1),round(y,2)) for b,x,y,_ in r447])
cols.sort(reverse=True); print('live hidden units flagged',len(cols)); print('%-36s unit  change orig gptq int4  input-weight  >4 >2   (norms relative to a typical column)'%'most changed live units')
for x,k,j,a,b,i,w,n4,n2 in cols[:16]: print(f'{k:<36} {j:4} {x:6.2f} {a:5.2f} {b:5.2f} {i:5.2f} {w:6.2f} {n4:6} {n2:4}')
for k,j in(('encoder.block.2.layer.2.mlp.wo',2911),('encoder.block.2.layer.2.mlp.wo',2907),('encoder.block.0.layer.2.mlp.wo',3040),('encoder.block.9.layer.2.mlp.wo',2778),('encoder.block.10.layer.2.mlp.wo',3029)):
    w=F.get_tensor(k.replace('wo','wi')+'.weight').float().norm(dim=1); o=F.get_tensor(k+'.weight').float()[:,j]; q=W[k][:,j]; print('unit',k.split('.')[2],j,'input-weight norm vs median %.2f (percentile %.0f) output norm %.3f -> %.3f, cosine %.2f'%(w[j]/w.median(),100*(w<w[j]).float().mean(),o.norm(),q.norm(),torch.cosine_similarity(o,q,0)))
