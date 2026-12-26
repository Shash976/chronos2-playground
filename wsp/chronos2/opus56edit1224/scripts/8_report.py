"""Put the numbers in ../numbers into template.html and write ../report.html. No GPU needed."""
import csv, json
from pathlib import Path
R = Path(__file__).resolve().parent.parent; PG = R.parents[2]; J = lambda n: json.loads((R / 'numbers' / n).read_text())
C, W = J('controls.json'), J('weights.json'); V = C['variants']; r = lambda x, n=4: round(float(x), n)
top = sorted(V['gptq']['new']['data'], key=lambda k: -V['gptq']['new']['data'][k]['gap'])[:4]
play = {}
for x in csv.DictReader(open(PG / 'results/scores_gifteval_pretrain_unused.csv')): play.setdefault(x['dataset'], {})[x['model']] = [float(x['MASE']), float(x['WQL'])]
names = {'chronos2_original': 'original', 'chronos2_int4': 'int4', 'chronos2_gptq-packed': 'gptq', 'chronos2_GPTQ-packed-56.edit': 'edit'}
D = dict(
    held=[dict(d=k, **{m: r(V[m]['new']['data'][k]['gap']) for m in ('int4', 'gptq', 'edit')}, n=V['edit']['new']['data'][k]['n']) for k in V['gptq']['new']['data']],
    controls={k: dict(new=r(v['new']['geo']), grp=r(v['grp']['geo'])) for k, v in V.items()},
    closer=r(sum(a < b for a, b in zip(C['windows']['edit'], C['windows']['gptq'])) / len(C['who'])), session=J('session.json'), neurons=J('neurons.json'),
    layers=[[x['layer'], r(100 * x['codes'], 1), r(100 * x['scale'], 2), x['n']] for x in W['layers']], position=[r(100 * x, 1) for x in W['position']], patch=W['patch'],
    examples=[x for k in top for x in J('examples.json') if x['dataset'] == k],
    play=[dict(d=k, **{names[m]: v[m] for m in names}) for k, v in play.items()])
t = (R / 'scripts/template.html').read_text(); assert t.count('/*DATA*/null') == 1
(R / 'report.html').write_text(t.replace('/*DATA*/null', json.dumps(D, separators=(',', ':')).replace('</', '<\\/'))); print('report.html', (R / 'report.html').stat().st_size // 1024, 'KB')
