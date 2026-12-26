"""python build.py STATE OUT : copy gptq-packed to OUT and put the edited codes and scales in the copy."""
import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
import shutil,hashlib,play,pack
from safetensors import safe_open
from safetensors.torch import save_file
src=Path(play.MODELS['gptq-packed']['packed']); st=torch.load(sys.argv[1]); dst=Path(sys.argv[2]); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); h0=sha(src)
dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy(src,dst)
with safe_open(dst,'pt') as f: T={k:f.get_tensor(k).clone() for k in f.keys()}; meta=f.metadata()
L=[k[:-7] for k in T if k.endswith('::codes')]; assert set(L)==set(st)
for k in L:
    u,s=st[k]; assert tuple(u.shape)==tuple(T[k+'::shape'].tolist()) and u.min()>=-7 and u.max()<=7 and torch.isfinite(s).all()
    c=(u.flatten()+7).to(torch.uint8); c=c[0::2]|(c[1::2]<<4); s=s.flatten().float().contiguous()
    assert c.shape==T[k+'::codes'].shape and s.shape==T[k+'::scales'].shape; T[k+'::codes'],T[k+'::scales']=c,s
tmp=dst.with_suffix('.tmp'); save_file(T,str(tmp),metadata=meta); w,o=pack.read(str(tmp))
for k in L:
    u,s=st[k]; g=u.shape[1]//s.shape[1]; assert torch.equal(w[k],u.float()*s.repeat_interleave(g,1))
_,o0=pack.read(str(src)); assert set(o)==set(o0) and all(torch.equal(o[k],o0[k]) for k in o0)
tmp.replace(dst); assert sha(src)==h0
print(f'{dst}\nsize {dst.stat().st_size} bytes, gptq-packed {src.stat().st_size} bytes; {len(L)} layers written; {len(o)} other tensors identical; gptq-packed unchanged')
