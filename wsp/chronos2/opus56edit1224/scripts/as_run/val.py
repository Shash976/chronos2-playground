import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *; import pickle
torch.set_float32_matmul_precision('high'); m=base_model(); ls=linears(m); ref=by_dataset(pickle.load(open(S+'/ref.pkl','rb'))['val']); V=load('val')
for n in sys.argv[1:]:
    st=torch.load(S+'/'+n); setw(ls,{k:u.float()*s.repeat_interleave(u.shape[1]//s.shape[1],1) for k,(u,s) in st.items()}); print(n,summary(by_dataset(evaluate(m,V)),ref),flush=True)
