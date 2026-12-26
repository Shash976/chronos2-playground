"""Step 2: keep the codes, tune the scales of all layers together so the final forecast matches the original's (Adam, cosine schedule).
    python 4_scales.py [STEPS, default 2000]   ->  scales.pt"""
from lib import *
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; LR, B1, B2, EVERY = 4e-4, .95, .98, 400
torch.set_float32_matmul_precision('high'); t0 = time.time(); m = base_model(); ls = linears(m); st = torch.load(WORK / 'codes.pt'); cur = dict(lr=1.)
class Layer:
    def __init__(p, k, l):
        u, s = st[k]; p.l = l; p.u0 = u; p.sh = (u.shape[0], -1, u.shape[1] // s.shape[1]); p.u = u.cuda().float().reshape(p.sh); p.s = s.cuda().float(); p.live = p.s > 1e-6
        p.a = torch.zeros_like(p.s); p.b = torch.zeros_like(p.s); p.n = 0; p.put(); l.weight.requires_grad_(True); l.weight.register_post_accumulate_grad_hook(p.step)
    @torch.no_grad()
    def put(p): p.l.weight.data.copy_((p.u * p.s[..., None]).reshape(p.l.weight.shape))
    @torch.no_grad()
    def step(p, w):
        G = w.grad.reshape(p.sh); w.grad = None
        if not torch.isfinite(G.sum()) or not G.any(): return
        g = (G * p.u).sum(-1) * p.s; p.n += 1; p.a.lerp_(g, 1 - B1); p.b.lerp_(g.square(), 1 - B2)
        p.s.mul_(torch.exp(-LR * cur['lr'] * (p.a / (1 - B1**p.n)) / ((p.b / (1 - B2**p.n)).sqrt() + 1e-20) * p.live)); p.put()
P = {k: Layer(k, l) for k, l in ls.items()}; V = load('val')
def check(t): print(f'step {t:5} {time.time() - t0:5.0f}s tuning-set gap {geo(evaluate(m, V)):.4f}', flush=True); torch.save({k: (p.u0, p.s.cpu()) for k, p in P.items()}, WORK / 'scales.pt')
check(0); B = sum((load(f'train_{i}') for i in (1, 2, 3, 4) if (WORK / f'train_{i}.pt').exists()), []); rng = np.random.default_rng(0); order = np.concatenate([rng.permutation(len(B)) for _ in range(STEPS // len(B) + 1)])[:STEPS]
for t, i in enumerate(order):
    cur['lr'] = min(1, (t + 1) / 50) * .5 * (1 + math.cos(math.pi * t / STEPS)); b = B[i]; T = b['t'].cuda().float()
    with torch.autocast('cuda', torch.float16): o = out(m, b)
    D = o.float() - T; sp = (T[:, :, 18] - T[:, :, 2]).mean((1, 2)).clamp_min(.05); (((D.square() + 1e-6).sqrt().mean((1, 2, 3)) / sp).mean() * 256).backward()
    if (t + 1) % EVERY == 0 or t + 1 == STEPS: check(t + 1)
