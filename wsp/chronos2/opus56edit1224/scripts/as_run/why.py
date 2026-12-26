import csv,re,json,numpy as np,collections
A=list(csv.DictReader(open('results/gifteval97/all.csv')))
g=np.array([[float(r['gptq_MASE_change_pct']),float(r['gptq_WQL_change_pct'])] for r in A])
i8=np.array([[float(r['int8_MASE_change_pct']),float(r['int8_WQL_change_pct'])] for r in A])
O=np.array([[float(r['original_MASE']),float(r['original_WQL'])] for r in A])
name=np.array([r['dataset'] for r in A]); term=np.array([r['term'] for r in A])
sl={'m4_weekly','m4_monthly','m4_daily','m4_yearly','m4_quarterly','hospital','covid_deaths','restaurant','car_parts_with_missing','temperature_rain_with_missing'}
slow=np.array([n in sl or n.split('/')[-1] in('D','W','M') for n in name])
fam=np.array([re.sub(r'^(m4|bizitobs|bitbrains|ett|kdd|us_births|jena|LOOP|M_DENSE|SZ).*',r'\1',n.split('/')[0]) for n in name])
rng=np.random.default_rng(0); u=np.unique(fam); print('families',len(u),list(u))
ix=[np.flatnonzero(fam==f) for f in u]
def ci(f,B=4000):
    o=[]
    for _ in range(B):
        j=np.concatenate([ix[i] for i in rng.integers(0,len(u),len(u))]); o.append(f(j))
    return np.nanpercentile(np.array(o,float),[2.5,97.5],axis=0)
geo=lambda v:100*np.expm1(np.log1p(v/100).mean(0))
c=ci(lambda j:geo(g[j])); print('all geomean',geo(g).round(2),'CI',c.round(2).tolist())
k=name!='covid_deaths'; print('without covid_deaths',geo(g[k]).round(2))
def row(t,m): 
    if m.any(): print(f'  {t:<34} n={m.sum():<3} fam={len(set(fam[m])):<3} MASE mean {g[m,0].mean():+.2f} med {np.median(g[m,0]):+.2f} worse>1%: {(g[m,0]>1).sum():<3} WQL mean {g[m,1].mean():+.2f} med {np.median(g[m,1]):+.2f} | int8 MASE {i8[m,0].mean():+.2f}')
row('hourly or faster',~slow); row('daily or slower',slow)
sh=term=='short'; row('hourly or faster, short term only',~slow&sh); row('daily or slower, short (all)',slow&sh)
m4=fam=='m4'; row('M4',m4); row('not M4',~m4); row('slow, not M4',slow&~m4); row('slow, not M4, not covid',slow&~m4&k); row('fast short, not M4',~slow&sh&~m4)
d=lambda j:[g[j][slow[j]&sh[j]][:,q].mean()-g[j][~slow[j]&sh[j]][:,q].mean() for q in(0,1)]
print('slow minus fast, short term: ',np.round(d(np.arange(97)),2),'CI',ci(d).round(2).tolist())
n2=lambda j:[np.median(g[j][slow[j]&sh[j]][:,0])-np.median(g[j][~slow[j]&sh[j]][:,0])]
print('same, medians MASE',np.round(n2(np.arange(97)),2),ci(n2).round(2).tolist())
lo=O[:,1]<0.05; print('original WQL < 0.05 = very predictable relative to size')
row('predictable, slow',lo&slow);row('predictable, fast',lo&~slow);row('others, slow',~lo&slow);row('others, fast',~lo&~slow)
def rk(x): return np.argsort(np.argsort(x))
sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]
f=lambda j:[sp(O[j][:,1],g[j][:,0]),sp(O[j][:,1],g[j][:,1]),sp(O[j][:,1],np.abs(g[j][:,0]))]
print('rank corr of original WQL with gptq change: MASE, WQL, |MASE|',np.round(f(np.arange(97)),2),'CI',ci(f,1500).round(2).tolist())
tot=np.log1p(g[:,0]/100); o=np.argsort(-tot); print('share of net MASE loss from worst 10 configs %.0f%%:'%(100*tot[o[:10]].sum()/tot.sum()),[f'{name[i]}' for i in o[:10]])
D=json.load(open('weights/gptq/manifest.json'))['meta']['calibration']['datasets']; T=sum(x['points_fit'] for x in D)
isfast=lambda q:q in('H','T','5T','15T','30T','4S'); print('calibration: daily or slower %.1f%% of points, %.0f%% of windows'%(100*sum(x['points_fit'] for x in D if not isfast(x['freq']))/T,100*sum(x['windows_fit'] for x in D if not isfast(x['freq']))/sum(x['windows_fit'] for x in D)))
