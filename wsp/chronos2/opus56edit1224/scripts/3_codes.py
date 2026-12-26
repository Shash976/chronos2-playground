"""Step 1: starting from gptq-packed, change 4-bit codes one input column at a time where that lowers the layer's output error,
then refit the scales. Output error is measured with a 50/50 mix of the two statistics.  python 3_codes.py  ->  codes.pt"""
from lib import *
from safetensors import safe_open
DAMP, MIX, SWEEPS = .02, .5, 3
Hs, _ = torch.load(WORK / 'plain.pt'); H2 = torch.load(WORK / 'forecast.pt'); G = packed('gptq-packed'); f = safe_open(str(play.resolve(play.MODELS['chronos2_original']['path']) / 'model.safetensors'), 'pt'); res = {}; ch = 0; n = 0
key = lambda k: k[:-1] + 'q' if k[-2:] in ('.k', '.v') else k.replace('residual_layer', 'hidden_layer')
@torch.no_grad()
def solve(k):
    u, s = G[k][0].float().cuda(), G[k][1].cuda().clone(); r, c = u.shape; g = c // s.shape[1]; W = f.get_tensor(k + '.weight').float().cuda()
    H = Hs[key(k)].cuda(); K = H2[k].cuda(); H = (1 - MIX) * H / H.diagonal().mean() + MIX * K / K.diagonal().mean(); d = H.diagonal(); H.diagonal().add_(DAMP * d.mean()); d = H.diagonal().clone()
    full = lambda: u * s.repeat_interleave(g, 1); err = lambda E: ((E @ H) * E).sum().item(); E = full() - W; e0 = err(E); A = E @ H; hist = [1.]
    for sweep in range(SWEEPS):
        Ut = u.T.contiguous(); At = A.T.contiguous(); st = s.T.contiguous()
        for j in range(c):
            sj = st[j // g]; new = (Ut[j] - At[j] / (d[j] * sj.clamp_min(1e-12))).round_().clamp_(-7, 7); new = torch.where(sj > 1e-6, new, Ut[j]); At.addr_(H[j], (new - Ut[j]) * sj); Ut[j] = new
        u = Ut.T.contiguous(); A = (full() - W) @ H
        for i in range(s.shape[1]):
            z = slice(i * g, i * g + g); C = u[:, z]; den = ((C @ H[z, z]) * C).sum(1); num = (A[:, z] * C).sum(1)
            ds = torch.where((den > 0) & (s[:, i] > 1e-6), -num / den.clamp_min(1e-30), 0.).clamp(-.3 * s[:, i], .3 * s[:, i]); s[:, i] += ds; A += (C * ds[:, None]) @ H[z, :]
        hist.append(err(full() - W) / e0)
        if hist[-2] - hist[-1] < .01: break
    return u.to(torch.int8).cpu(), s.cpu(), hist[-1]
for k in G: u, s, e = solve(k); res[k] = (u, s); ch += int((u != G[k][0]).sum()); n += u.numel()
torch.save(res, WORK / 'codes.pt'); print(f'layers {len(res)}, codes changed {ch / n:.2%}')
