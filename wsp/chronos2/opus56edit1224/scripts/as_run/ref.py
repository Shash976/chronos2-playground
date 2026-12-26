import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import pickle
class Same:  # the original's own saved forecasts, scored against the true values
    pass
import lib
torch.set_float32_matmul_precision('high'); res={}; lib.out=lambda m,b,dev='cuda':(b['t'].to(dev).float(),torch.zeros(1,device=dev))
for w in('val','seen','new'): res[w]=lib.evaluate(None,load(w))
pickle.dump(res,open(S+'/ref.pkl','wb')); r=by_dataset(res['new']); print({k:(round(float(v['wql']),4),round(float(v['mae']),3)) for k,v in r.items()})
