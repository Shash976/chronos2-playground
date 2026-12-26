import sys,json,re
sys.path.insert(0,'.')
import numpy as np, torch, play
from safetensors import safe_open
torch.set_num_threads(6)
f=safe_open(str(play.resolve(play.MODELS['original']['path'])/'model.safetensors'),'pt')
L=json.load(open('weights/gptq/manifest.json'))['meta']['layers']
for k in L:
    if not re.search(r'wo$|layer\.1\.self_attention\.[qk]$|output_layer$|patch_embedding.residual',k): continue
    q=torch.from_numpy(np.load(f'weights/gptq/{k}__b4.npy')); z=q.abs().amax(0)==0
    if not z.any(): continue
    o=f.get_tensor(k+'.weight').float(); zi=play.round_weights(o,4).abs().amax(0)==0
    cn=o.norm(dim=0)**2
    print(f"zero: {k:<42} gptq {int(z.sum()):5} int4 {int(zi.sum()):5} both {int((z&zi).sum()):5}  share of layer energy in gptq-zeroed columns {float(cn[z].sum()/cn.sum()):.3%}")
