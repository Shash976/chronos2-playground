import sys,re; sys.path.insert(0,'.')
import numpy as np,torch,pack,play,collections
from safetensors import safe_open
torch.set_num_threads(8)
F=safe_open(str(play.resolve(play.MODELS['original']['path'])/'model.safetensors'),'pt'); W,_=pack.read('weights/gptq-packed/model.safetensors')
P=safe_open('weights/gptq-packed/model.safetensors','pt'); n=0; hist=np.zeros(5); top=[]; big=[]; pos=[[],[]]; pi=[[],[]]; heads=[]; cl=0; clE=0; E=0; samp=[]
for k in sorted(W):
    o=F.get_tensor(k+'.weight').float(); q=W[k]; s=P.get_tensor(k+'::scales'); r,c=o.shape; g=c//(len(s)//r); st=s.reshape(r,-1).repeat_interleave(g,1)
    d=(q-o)/st.clamp_min(1e-12); a=d.abs(); n+=o.numel()
    hist+=[int((a<=.5).sum()),int(((a>.5)&(a<=1)).sum()),int(((a>1)&(a<=2)).sum()),int(((a>2)&(a<=4)).sum()),int((a>4).sum())]
    e=(q-o)**2; E+=e.sum().item(); C=o.abs()>7.5*st; cl+=int(C.sum()); clE+=e[C].sum().item()
    i=(q-o).abs().flatten().topk(2).indices; top+=[(k,int(x)//c,int(x)%c,o.flatten()[x].item(),q.flatten()[x].item(),st.flatten()[x].item()) for x in i]
    i=o.abs().flatten().topk(2).indices; big+=[(k,int(x)//c,int(x)%c,o.flatten()[x].item(),q.flatten()[x].item(),(o.abs().max()/o.std()).item()) for x in i]
    if c in(768,3072):
        t=(d**2).mean(0); pos[c==3072].append(t.reshape(12,-1).mean(1).sqrt().numpy())
        ri=play.round_weights(o,4); pi[c==3072].append((((ri-o)/st.clamp_min(1e-12))**2).mean(0).reshape(12,-1).mean(1).sqrt().numpy())
    if 'attention' in k and k[-1] in 'qkv':
        h=lambda x:(x**2).reshape(12,64,768).sum((1,2)); R=(h(q-o)/h(o)).sqrt(); heads+=[(R[j].item(),k,j) for j in range(12)]
    if k=='encoder.block.0.layer.0.self_attention.q': ri=play.round_weights(o,4); samp=[(j,o[0,j].item(),q[0,j].item(),ri[0,j].item()) for j in list(range(4))+list(range(764,768))]
print('weights',n,'distance moved in steps: <=0.5, 0.5-1, 1-2, 2-4, >4  %',np.round(100*hist/n,4).tolist(),'counts >2',hist[3:].tolist())
print('clipped weights %d (%.2f%%) carry %.1f%% of squared change'%(cl,100*cl/n,100*clE/E))
for j,t in((0,'768'),(1,'3072')): print('rms move in steps by position across the row, inputs',t,'gptq',np.mean(pos[j],0).round(2).tolist(),'int4',np.mean(pi[j],0).round(2).tolist())
print('largest single changes'); [print('  %-42s [%d,%d] %+.4f -> %+.4f  (%.1f steps)'%(k,i,j,a,b,abs(a-b)/s)) for k,i,j,a,b,s in sorted(top,key=lambda x:-abs(x[3]-x[4]))[:8]]
print('largest original weights'); [print('  %-42s [%d,%d] %+.4f -> %+.4f  (layer max %.0f x std)'%x) for x in sorted(big,key=lambda x:-abs(x[3]))[:8]]
print('most changed heads',[(k.replace('encoder.block.','b').replace('.self_attention',''),h,round(v,2)) for v,k,h in sorted(heads,reverse=True)[:8]],'median %.2f'%np.median([h[0] for h in heads]))
print('sample row 0 of block 0 time q: col, original, gptq, int4'); [print('   %d %+.5f %+.5f %+.5f'%x) for x in samp]
from chronos.chronos2 import model as M; import inspect
src=inspect.getsource(M.Chronos2Model); print('--- source lines'); [print('  ',l.strip()) for l in src.splitlines() if re.search(r'torch\.cat|rearrange|time_enc|arcsinh',l)][:0]
for k in('hidden_layer','residual_layer'):
    k='input_patch_embedding.'+k; o=F.get_tensor(k+'.weight').float(); q=W[k]; ri=play.round_weights(o,4)
    for b in range(3):
        z=slice(16*b,16*b+16); f=lambda x:((x[:,z]-o[:,z]).norm()/o[:,z].norm()).item(); print(f'  {k} inputs {16*b}-{16*b+15}: rms weight {o[:,z].pow(2).mean().sqrt():.5f}  relative change gptq {f(q):.3f} int4 {f(ri):.3f}  zero in gptq {(q[:,z]==0).float().mean():.1%}')
for k in('output_layer','residual_layer'):
    k='output_patch_embedding.'+k; o=F.get_tensor(k+'.weight').float(); q=W[k]; R=((q-o).norm(dim=1)/o.norm(dim=1)).reshape(21,16); print(' ',k,'relative change by first index (21)',R.mean(1).numpy().round(3).tolist(),'by second (16)',R.mean(0).numpy().round(3).tolist())
