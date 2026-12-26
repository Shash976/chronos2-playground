import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import play,pack,pickle
torch.set_float32_matmul_precision('high'); t0=time.time(); m=base_model(); ls=linears(m); names=sys.argv[1:]; ref=pickle.load(open(S+'/ref.pkl','rb')); g=load('grp')
with torch.no_grad():
    for b in g: b['t']=out(m,b)[0].cpu()
O={k:l.weight.detach().cpu().clone() for k,l in ls.items()}; f=S+'/final.pkl'; R=pickle.load(open(f,'rb')) if os.path.exists(f) else {}
def W(n):
    if n=='int4': return {k:play.round_weights(w,4) for k,w in O.items()}
    if n=='gptq': return pack.read(play.MODELS['gptq-packed']['packed'])[0]
    if n.endswith('.safetensors'): return pack.read(n)[0]
    return {k:u.float()*s.repeat_interleave(u.shape[1]//s.shape[1],1) for k,(u,s) in torch.load(S+'/'+n).items()}
for n in names:
    setw(ls,W(n)); R[n]={w:evaluate(m,load(w) if w!='grp' else g) for w in('seen','new','grp')}; pickle.dump(R,open(f,'wb')); print(n,'%.0fs'%(time.time()-t0))
    for w in R[n]: print('   ',w,summary(by_dataset(R[n][w]),by_dataset(ref[w]) if w in ref else None),flush=True)
