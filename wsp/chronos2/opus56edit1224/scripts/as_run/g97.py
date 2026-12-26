import csv,numpy as np,collections
B='results/gifteval97/'
A=list(csv.DictReader(open(B+'all.csv')))
one={m:{(r['dataset'],r['term']):r for r in csv.DictReader(open(B+m+'.csv'))} for m in('original','int8','gptq')}
bad=0
for r in A:
    k=(r['dataset'],r['term'])
    for m in one:
        for x in('MASE','WQL'): bad+=abs(float(one[m][k][x])-float(r[f'{m}_{x}']))>1e-12
    for m in('int8','gptq'):
        for x in('MASE','WQL'): bad+=abs((float(r[f'{m}_{x}'])/float(r[f'original_{x}'])-1)*100-float(r[f'{m}_{x}_change_pct']))>6e-4
print('configs',len(A),'inconsistencies',bad,'datasets',len({r['dataset'] for r in A}))
S={(r['model'],r['dataset'],r['term']):r for r in csv.DictReader(open('results/scores.csv')) if r['device']=='cuda'}
print('against scores.csv (cuda): relative difference')
for (m,d,t),r in S.items():
    k=(d,t)
    if m in one and k in one[m]: print('  ',m,d,t,*['%+.1e'%(float(one[m][k][x])/float(r[x])-1) for x in('MASE','WQL')])
c={m:np.array([[float(r[f'{m}_{x}'])/float(r[f'original_{x}'])-1 for x in('MASE','WQL')] for r in A]) for m in('int8','gptq')}
rng=np.random.default_rng(0)
ds=np.array([r['dataset'].split('/')[0] for r in A]); u=np.unique(ds)
ix=[np.flatnonzero(ds==n) for n in u]
def boot(v):
    out=[]
    for _ in range(4000):
        out.append(v[np.concatenate([ix[i] for i in rng.integers(0,len(u),len(u))])].mean(0))
    return np.percentile(out,[2.5,97.5],axis=0)
from math import comb
for m,v in c.items():
    b=boot(v); g=np.expm1(np.log1p(v).mean(0))
    print(f'\n{m}: dataset families {len(u)}')
    for j,x in enumerate(('MASE','WQL')):
        a=v[:,j]; print(f'  {x}: mean {a.mean():+.3%} geomean {g[j]:+.3%} median {np.median(a):+.3%} sd {a.std():.3%} min {a.min():+.2%} max {a.max():+.2%} | better {int((a<0).sum())} worse {int((a>0).sum())} | within1% {int((a<=.01).sum())} >2% {int((a>.02).sum())} | cluster 95% CI {b[0,j]:+.2%}..{b[1,j]:+.2%}')
    print('  within 1% on both',int((v<=.01).all(1).sum()),'better on both',int((v<0).all(1).sum()),'worse on both',int((v>0).all(1).sum()))
g=c['gptq']
print('\ngptq MASE/WQL change corr %.2f ; gptq vs int8 change corr MASE %.2f'%(np.corrcoef(g.T)[0,1],np.corrcoef(g[:,0],c['int8'][:,0])[0,1]))
import re
def freq(r):
    d=r['dataset']
    return d.split('/')[1] if '/' in d else {'m4_weekly':'W','m4_monthly':'M','m4_daily':'D','m4_hourly':'H','m4_yearly':'A','m4_quarterly':'Q','hospital':'M','covid_deaths':'D','us_births':'D'}.get(d,'?'+d)
def grp(name,f):
    G=collections.defaultdict(list)
    for r,v in zip(A,g): G[f(r)].append(v)
    print('\nby',name)
    for k,v in sorted(G.items(),key=lambda x:np.mean([y[0] for y in x[1]])):
        v=np.array(v); print(f'  {k:<16} n={len(v):<3} MASE {v[:,0].mean():+.2%} (median {np.median(v[:,0]):+.2%})  WQL {v[:,1].mean():+.2%} (median {np.median(v[:,1]):+.2%})  worse on MASE {int((v[:,0]>0).sum())}')
grp('frequency',freq); grp('term',lambda r:r['term'])
grp('term, 21 datasets with all three',lambda r:r['term'] if sum(x['dataset']==r['dataset'] for x in A)==3 else 'short only')
o=np.array([[float(r['original_MASE']),float(r['original_WQL'])] for r in A])
print('\ncorr of gptq change with log original score: MASE %.2f WQL %.2f'%tuple(np.corrcoef(np.log(o[:,j]),g[:,j])[0,1] for j in(0,1)))
t=np.argsort(-g[:,0]); keep=np.ones(len(g),bool); keep[t[:3]]=0
print('mean without 3 worst MASE configs: MASE %+.3f%% WQL %+.3f%%'%tuple(100*g[keep].mean(0)))
