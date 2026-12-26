"""What changed between gptq-packed and the edited copy, layer by layer (CPU only). Writes ../numbers/weights.json."""
from lib import *
from safetensors import safe_open
torch.set_num_threads(6); G, E = packed('gptq-packed'), packed('GPTQ-packed-56.edit'); f = safe_open(str(play.resolve(play.MODELS['chronos2_original']['path']) / 'model.safetensors'), 'pt')
L = []; h0 = np.zeros(15, int); h1 = np.zeros(15, int); pos = np.zeros(12); cnt = np.zeros(12); step = collections.Counter(); T = np.zeros(3); sc = []
for k in G:
    (a, s), (b, t) = G[k], E[k]; o = f.get_tensor(k + '.weight').float(); d = (b.int() - a.int()).abs(); w0, w1 = weight(a, s), weight(b, t); live = s > 1e-6
    h0 += np.bincount(a.flatten().numpy() + 7, minlength=15); h1 += np.bincount(b.flatten().numpy() + 7, minlength=15)
    for v, n in zip(*np.unique(d.numpy(), return_counts=True)): step[int(v)] += int(n)
    if a.shape[1] >= 768: c = (d > 0).float().mean(0).reshape(12, -1).mean(1).numpy(); pos += c * d.numel(); cnt += d.numel()
    T += [float((w0 - o).norm()**2), float((w1 - o).norm()**2), float(o.norm()**2)]; r = (t[live] / s[live] - 1); sc.append(r)
    L.append(dict(layer=k, n=d.numel(), codes=float((d > 0).float().mean()), scale=float(r.abs().median()), dist0=float((w0 - o).norm() / o.norm()), dist1=float((w1 - o).norm() / o.norm())))
sc = torch.cat(sc).numpy(); hist, edges = np.histogram(np.clip(sc, -.1, .1), bins=40, range=(-.1, .1))
k = 'encoder.block.0.layer.0.self_attention.o'; z = (slice(100, 124), slice(0, 48)); (a, s), (b, t) = G[k], E[k]; o = f.get_tensor(k + '.weight').float()
wo = [k for k in G if k.endswith('.wo')]; grown = {}
for n, X in (('gptq', G), ('edit', E)):
    c = 0
    for k2 in wo + ['output_patch_embedding.output_layer', 'input_patch_embedding.output_layer']:
        i = f.get_tensor((k2.replace('.wo', '.wi') if k2 in wo else k2.replace('output_layer', 'hidden_layer')) + '.weight').float().norm(dim=1); q = f.get_tensor(k2 + '.weight').float().norm(dim=0)
        c += int(((i > .2 * i.median() if k2 in wo else i > .05 * i.max()) & (weight(*X[k2]).norm(dim=0) > 1.5 * q)).sum())
    grown[n] = c
J = dict(layers=L, codes_before=h0.tolist(), codes_after=h1.tolist(), step={str(k): v for k, v in step.items()}, position=(pos / cnt).tolist(), distance=[float((T[0] / T[2])**.5), float((T[1] / T[2])**.5)],
         scale_hist=hist.tolist(), scale_edges=edges.tolist(), scale_median=float(np.median(np.abs(sc))), grown=grown,
         patch=dict(layer=k, rows=[100, 124], cols=[0, 48], before=a[z].tolist(), after=b[z].tolist(), real=(o[z] / s[100:124, :1]).numpy().round(2).tolist()))
(HERE.parent / 'numbers/weights.json').write_text(json.dumps(J)); n = sum(step.values())
print('codes changed %.2f%%' % (100 * (1 - step[0] / n)), 'by one %.2f%%' % (100 * step[1] / n), 'distance', J['distance'], 'grown', grown, 'scale median change %.2f%%' % (100 * J['scale_median'])); print('by position', np.round(100 * pos / cnt, 1).tolist())
