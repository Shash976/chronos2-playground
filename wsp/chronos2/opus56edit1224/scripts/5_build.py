"""Copy gptq-packed and put the edited codes and scales in the copy.  python 5_build.py OUT.safetensors
Refuses to write anything that is not valid 4-bit; checks that every other tensor and gptq-packed itself stay the same."""
from lib import *
import hashlib, shutil
from safetensors import safe_open
from safetensors.torch import save_file
src = play.resolve(play.MODELS['chronos2_gptq-packed']['packed']); st = torch.load(WORK / 'scales.pt'); dst = Path(sys.argv[1]); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); h0 = sha(src)
assert not dst.exists(), f'{dst} exists'; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, dst)
with safe_open(dst, 'pt') as f: T = {k: f.get_tensor(k).clone() for k in f.keys()}; meta = f.metadata()
L = [k[:-7] for k in T if k.endswith('::codes')]; assert set(L) == set(st)
for k in L:
    u, s = st[k]; assert u.min() >= -7 and u.max() <= 7 and torch.isfinite(s).all(); c = (u.flatten() + 7).to(torch.uint8); c = c[0::2] | (c[1::2] << 4); s = s.flatten().float().contiguous()
    assert c.shape == T[k + '::codes'].shape and s.shape == T[k + '::scales'].shape; T[k + '::codes'], T[k + '::scales'] = c, s
tmp = dst.with_suffix('.tmp'); save_file(T, str(tmp), metadata=meta); w, o = pack.read(str(tmp)); _, o0 = pack.read(str(src))
assert all(torch.equal(w[k], weight(*st[k])) for k in L) and set(o) == set(o0) and all(torch.equal(o[k], o0[k]) for k in o0)
tmp.replace(dst); assert sha(src) == h0; print(dst, dst.stat().st_size, 'bytes')
