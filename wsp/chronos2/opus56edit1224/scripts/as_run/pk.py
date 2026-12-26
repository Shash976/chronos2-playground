import sys,os,json; sys.path.insert(0,'.')
import numpy as np,torch,pack
f='weights/gptq-packed/model.safetensors'; w,o=pack.read(f)
F=json.load(open('weights/gptq/manifest.json'))['files']
print('packed: MB %.1f, layers %d, same names %s, layers that differ from gptq %d, other tensors %d (%d values)'%(os.path.getsize(f)/1e6,len(w),set(w)==set(F),sum(not np.array_equal(w[k].numpy(),np.load(f'weights/gptq/{k}__b4.npy')) for k in F),len(o),sum(t.numel() for t in o.values())))
rows=sum(v.shape[0] for v in w.values()); print('int8 if packed: MB %.1f'%((sum(v.numel() for v in w.values())+2*rows+4*38304)/1e6))
