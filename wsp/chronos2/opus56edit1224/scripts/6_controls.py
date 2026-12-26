"""Held-out scores of gptq-packed, the edited copy, and controls. Uses `unused` only. Writes ../numbers/controls.json, examples.json and neurons.json.
    python 6_controls.py            everything
    python 6_controls.py NAME...    only these versions, added to controls.json"""
from lib import *
torch.set_float32_matmul_precision('high'); torch.manual_seed(0); t0 = time.time(); D = HERE.parent / 'numbers'
m = base_model(); ls = linears(m); O = {k: l.weight.detach().cpu().clone() for k, l in ls.items()}
G, E = packed('gptq-packed'), packed('GPTQ-packed-56.edit'); S = {w: load(w) for w in ('new', 'seen', 'grp')}
part = lambda k: 'io' if 'patch' in k else {'0': 'time', '1': 'group', '2': 'mlp'}[k.split('.')[4]]
def rand(k):                                           # as many codes changed as in the edit, by one level, at random places
    u, s = G[k]; n = int((u != E[k][0]).sum()); u = u.clone().flatten(); i = torch.randperm(len(u))[:n]
    d = torch.where(torch.rand(n) < .5, 1, -1).to(torch.int8); d = torch.where((u[i] + d).abs() > 7, -d, d); u[i] += d; return weight(u.reshape(E[k][0].shape), s)
only = lambda p: {k: weight(*(E if part(k) == p or k.startswith(p) else G)[k]) for k in G}
V = {'gptq': lambda: {k: weight(*G[k]) for k in G}, 'edit': lambda: {k: weight(*E[k]) for k in E}, 'int4': lambda: {k: play.round_weights(w, 4) for k, w in O.items()},
     'codes only': lambda: {k: weight(E[k][0], G[k][1]) for k in G}, 'scales only': lambda: {k: weight(G[k][0], E[k][1]) for k in G}, 'random codes': lambda: {k: rand(k) for k in G},
     'only mlp': lambda: only('mlp'), 'only time': lambda: only('time'), 'only group': lambda: only('group'), 'only io': lambda: only('io'),
     'only input': lambda: only('input_patch'), 'only output': lambda: only('output_patch'), 'all but io': lambda: {k: weight(*(G if part(k) == 'io' else E)[k]) for k in G}}
old = json.loads((D / 'controls.json').read_text()) if sys.argv[1:] else {}; res = old.get('variants', {}); Q = {}; W = old.get('windows', {})
for n, f in V.items():
    if sys.argv[1:] and n not in sys.argv[1:]: continue
    setw(ls, f()); keep = [] if n in ('gptq', 'edit') else None; r = {'new': evaluate(m, S['new'], keep=keep), 'grp': evaluate(m, S['grp'])}
    if n in ('gptq', 'edit', 'int4'): r['seen'] = evaluate(m, S['seen'])
    if keep: Q[n] = keep
    W[n] = [round(float(x[1]), 5) for x in r['new']]
    res[n] = {w: dict(geo=geo(x), data={k: {a: float(b) for a, b in v.items()} for k, v in by_dataset(x).items()}) for w, x in r.items()}
    print(f"{n:<13}", ' '.join(f"{w} {v['geo']:.4f}" for w, v in res[n].items()), f'{time.time() - t0:.0f}s', flush=True)
    (D / 'controls.json').write_text(json.dumps(dict(variants=res, windows={k: W[k] for k in W if k in ('gptq', 'edit')}, who=[k for b in S['new'] for k in b['who']]), indent=1))
if sys.argv[1:]: raise SystemExit
# examples: in each dataset, the window where gptq's gap is the dataset's median (not hand-picked)
ex = []; at = 0; pos = []
for bi, b in enumerate(S['new']): pos += [(bi, i) for i in range(len(b['who']))]
who = np.array([k for b in S['new'] for k in b['who']]); g = np.array(W['gptq'])
for k in HELD:
    idx = np.flatnonzero(who == k); j = idx[np.argsort(g[idx])[len(idx) // 2]]; bi, i = pos[j]; b = S['new'][bi]; h = b['h']
    T = b['t'][i:i + 1].float().permute(0, 2, 1, 3).reshape(1, 21, -1)[:, :, :h]; o = raw(T[:, QI], b['x'][i:i + 1], h)[0][0].numpy()
    x = b['x'][i].numpy(); x = x[~np.isnan(x)][-max(3 * h, 24):] if h < 100 else b['x'][i].numpy()[-h:]
    c = lambda q: [[None if not np.isfinite(z) else float(f'{z:.5g}') for z in q[a]] for a in (0, 4, 8)]; cl = lambda z: [None if not np.isfinite(a) else float(f'{a:.5g}') for a in z]
    ex.append(dict(dataset=k, h=h, gap_gptq=W['gptq'][j], gap_edit=W['edit'][j], past=cl(x), truth=cl(b['y'][i].numpy()), original=c(o), gptq=c(Q['gptq'][bi][i]), edit=c(Q['edit'][bi][i])))
(D / 'examples.json').write_text(json.dumps(ex))
# do the neurons that GPTQ rewrote explain where it goes wrong?
setw(ls, O); F = {}; cur = {}
for k in ls:
    if k.endswith('.wo'):
        wi = O[k.replace('.wo', '.wi')].norm(dim=1); live = wi > .2 * wi.median(); F[k] = (live & (weight(*G[k]).norm(dim=0) > 1.5 * O[k].norm(dim=0))).nonzero()[:, 0]
def hook(k):
    Dw = (weight(*G[k]) - O[k]).cuda(); j = F[k].cuda()
    def f(_, i, o):
        a = i[0].float(); mk = cur['m'][:, :a.shape[1], None]; r = ((o.float()**2) * mk).sum((1, 2)); cur['r'].append(torch.stack([((a[..., j] @ Dw[:, j].T)**2 * mk).sum((1, 2)) / r, ((a @ Dw.T)**2 * mk).sum((1, 2)) / r], 1))
    return f
[ls[k].register_forward_hook(hook(k)) for k in F if len(F[k])]; Z = collections.defaultdict(list)
with torch.no_grad():
    for w in ('seen', 'new'):
        for b in S[w]:
            x = b['x'].cuda(); L = x.shape[1]; P = math.ceil(L / 16); xx = torch.nn.functional.pad(~x.isnan(), (P * 16 - L, 0))
            cur.update(m=torch.cat([xx.reshape(len(x), P, 16).any(2), torch.ones(len(x), 1 + b['n'], dtype=bool, device='cuda')], 1).float(), r=[])
            with torch.autocast('cuda', torch.float16): out(m, b)
            for k, v in zip(b['who'], torch.stack(cur['r']).sum(0).sqrt().cpu().numpy()): Z[k].append(v)
gap = {**{k: v['gap'] for k, v in res['gptq']['seen']['data'].items()}, **{k: v['gap'] for k, v in res['gptq']['new']['data'].items()}}
(D / 'neurons.json').write_text(json.dumps([dict(dataset=k, injected=float(np.mean(Z[k], 0)[0]), mlp_error=float(np.mean(Z[k], 0)[1]), gap=gap[k]) for k in gap])); rk = lambda x: np.argsort(np.argsort(x))
print('rank correlation, rewritten neurons vs gap: %.2f' % np.corrcoef(rk([np.mean(Z[k], 0)[0] for k in gap]), rk([gap[k] for k in gap]))[0, 1], f'{time.time() - t0:.0f}s')
