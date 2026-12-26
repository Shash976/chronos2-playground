import csv,json,collections,numpy as np
R=[r for r in csv.DictReader(open('results/scores.csv')) if r['model']!='gptq-edit']
K={(r['model'],r['dataset'],r['term'],r['device']):r for r in R}
print('cpu vs cuda, same model: relative difference')
for r in R:
    if r['device']=='cpu':
        g=K.get((r['model'],r['dataset'],r['term'],'cuda'))
        if g: print('  ',r['model'],r['dataset'],*['%.1e'%abs(float(g[m])/float(r[m])-1) for m in('MASE','WQL')])
F=collections.defaultdict(list)
for r in csv.DictReader(open('results/forecast.csv')):
    if r['model']!='gptq-edit': F[r['model']].append([float(r[f'q{q/10}']) for q in range(1,10)])
F={k:np.array(v) for k,v in F.items()}; o=F['original']
print('forecast: signed shift by quantile (mean over steps, % of original), steps above original at median')
for m in F:
    if m=='original': continue
    a=F[m]; d=(a-o)/o*100
    print(f'  {m:<6}',' '.join('%+.1f'%x for x in d.mean(0)),' above:',int((a[:,4]>o[:,4]).sum()),'/',len(o),' wider steps:',int(((a[:,8]-a[:,0])>(o[:,8]-o[:,0])).sum()))
    w=lambda z,i,j:(z[:,j]-z[:,i]).mean()
    print('     median diff / original 10-90 width: %.1f%%'%(100*np.abs(a[:,4]-o[:,4]).mean()/w(o,0,8)),' lower half width %+.0f%% upper half %+.0f%%'%(100*(w(a,0,4)/w(o,0,4)-1),100*(w(a,4,8)/w(o,4,8)-1)))
M=json.load(open('weights/gptq/manifest.json'))['meta']; L={k:v['4'] for k,v in M['layers'].items()}
print('mlp.wo by block: unexercised, gptq/rtn holdout; mlp.wi; time q; ')
x=[];y=[]
for b in range(12):
    f=lambda n:(lambda v:v['holdout_gptq_output_error']/v['holdout_rtn_output_error'])(L[f'encoder.block.{b}.layer.{n}'])
    u=L[f'encoder.block.{b}.layer.2.mlp.wo']['unexercised_inputs']; x.append(u);y.append(f('2.mlp.wo'))
    print(f"  {b:<3}{u:>5} {f('2.mlp.wo'):.3f}  {f('2.mlp.wi'):.3f}  {f('0.self_attention.q'):.3f}")
print('corr unexercised vs wo ratio %.2f'%np.corrcoef(x,y)[0,1])
g=np.array([(v['holdout_gptq_output_error']/v['holdout_rows'])/(v['gptq_output_error']/v['rows']) for v in L.values()])
n=np.array([(v['holdout_rtn_output_error']/v['holdout_rows'])/(v['rtn_output_error']/v['rows']) for v in L.values()])
print('holdout/fit per row: gptq %.2f rtn %.2f ; generalisation gap (ratio of the two) median %.3f max %.3f'%(np.median(g),np.median(n),np.median(g/n),(g/n).max()))
D=M['calibration']['datasets']; T=sum(d['points_fit'] for d in D)
for f in ('H','D','M'): print('calibration share',f,'%.1f%% of points, %d windows'%(100*sum(d['points_fit'] for d in D if d['freq']==f)/T,sum(d['windows_fit'] for d in D if d['freq']==f)))
print('scored datasets in calibration list:',[d for d in ('ett1','hospital','solar') if any(d in x['dataset'].lower() for x in D)])
