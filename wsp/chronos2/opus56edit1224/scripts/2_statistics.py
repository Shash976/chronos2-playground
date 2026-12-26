"""How each layer's inputs behave on the editing data.  python 2_statistics.py plain | forecast  [EVERY_NTH_BATCH, default 3]
plain: every window counts by 1/sqrt(its length), so long hourly series do not dominate.
forecast: every token counts by how strongly the layer's output there moves the original's final forecast (backward pass)."""
from lib import *
kind = sys.argv[1]; nth = int(sys.argv[2]) if len(sys.argv) > 2 else 3
torch.set_float32_matmul_precision('high'); torch.manual_seed(0); m = base_model(); ls = linears(m); Hs = {}; cur = {}; nt = 0
def add(k, a): Hs.setdefault(k, torch.zeros(a.shape[1], a.shape[1], device='cuda')).addmm_(a.T, a)
if kind == 'plain':
    def hk(k):
        def f(_, i, o):
            a = i[0].float().reshape(-1, i[0].shape[-1])   # group attention sees (patch, series), the rest (series, patch)
            w = cur['wg'] if '.layer.1.' in k else cur['wo'] if k.startswith('output_patch') else cur['w'] if not k.startswith('input_patch') else cur['wc'] if i[0].shape[1] != cur['n'] else cur['wo']
            j = w > 0; add(k, a[j] * w[j].sqrt()[:, None])
        return f
    for k, l in ls.items():
        if k[-2:] not in ('.k', '.v') and 'residual' not in k: l.register_forward_hook(hk(k))   # k, v share q's input
    with torch.no_grad():
        for b in load('train_1')[::nth]:
            x = b['x']; n = b['n']; L = x.shape[1]; P = math.ceil(L / 16)
            if P == n: continue
            mk = torch.nn.functional.pad(~x.isnan(), (P * 16 - L, 0)).reshape(len(x), P, 16).any(2).float(); w = 1 / (mk.sum(1, keepdim=True) + 1 + n).sqrt()
            full = torch.cat([mk, torch.ones(len(x), 1 + n)], 1) * w; c = lambda z: z.reshape(-1).cuda(); cur.update(w=c(full), wg=c(full.T), wo=c(torch.ones(len(x), n) * w), wc=c(mk * w), n=n)
            with torch.autocast('cuda', torch.float16): out(m, b)
            nt += int((full > 0).sum())
    torch.save(({k: v.cpu() for k, v in Hs.items()}, nt), WORK / 'plain.pt')
else:
    for l in (m.input_patch_embedding.hidden_layer, m.input_patch_embedding.residual_layer): l.bias.requires_grad_(True)   # only to start the graph
    def hk(k):
        def f(_, i, o):
            x = i[0].detach()
            def g(G):
                w = G.float().square().sum(-1).reshape(-1); s = w.mean()
                if not torch.isfinite(s) or s == 0: return
                w = (w / s).clamp(max=20) * s / 2**24; j = w > 0; add(k, x.float().reshape(-1, x.shape[-1])[j] * w[j].sqrt()[:, None])
            o.register_hook(g)
        return f
    for k, l in ls.items(): l.register_forward_hook(hk(k))
    for b in load('train_1')[::nth] + load('train_2')[::nth]:
        with torch.autocast('cuda', torch.float16): o = out(m, b)
        T = b['t'].cuda().float(); sp = (T[:, :, 18] - T[:, :, 2]).mean((1, 2)).clamp_min(.05)
        ((o.float() * torch.randn_like(T)).sum((1, 2, 3)) / sp / T[0].numel()**.5).sum().mul(2**6).backward()
    torch.save({k: v.cpu() for k, v in Hs.items()}, WORK / 'forecast.pt')
print(kind, 'layers', len(Hs), 'tokens', nt)
