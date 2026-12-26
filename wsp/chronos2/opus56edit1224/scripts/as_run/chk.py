import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import play,pack
torch.set_num_threads(8); st=torch.load(S+'/cd.pt'); G,_=pack.read(play.MODELS['gptq-packed']['packed']); from safetensors import safe_open
P=safe_open(play.MODELS['gptq-packed']['packed'],'pt'); lo=hi=n=0; ds=[]
for k,(u,s) in st.items():
    a=pack.unpack_layer(P.get_tensor(k+'::codes').numpy(),np.ones(s.numel(),np.float32),tuple(u.shape)); d=(torch.from_numpy(a)-u).abs(); n+=u.numel(); lo+=int((d==1).sum()); hi+=int((d>1).sum()); s0=P.get_tensor(k+'::scales'); ds.append((s.flatten()/s0.clamp_min(1e-12)-1)[s0>1e-6].abs())
    assert u.min()>=-7 and u.max()<=7 and torch.isfinite(s).all() and (s>=0).all()
ds=torch.cat(ds); print(f'step 1: codes changed by one level {lo/n:.2%}, by more {hi/n:.2%}; scales: median change {ds.median():.2%}, 99th percentile {ds.quantile(.99) if ds.numel()<1.6e7 else 0:.2%}; all codes in -7..7')
