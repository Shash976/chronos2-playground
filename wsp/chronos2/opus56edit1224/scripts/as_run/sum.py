import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *; import pickle,csv
R=pickle.load(open(S+'/final.pkl','rb')); N=[n for n in R if n.endswith('.safetensors')][0]; rng=np.random.default_rng(0); geo=lambda x:np.exp(np.log(x).mean())
for w in('seen','new','grp'):
    g,e,i=(by_dataset(R[n][w]) for n in('gptq',N,'int4')); K=list(g); r=np.array([e[k]['gap']/g[k]['gap'] for k in K]); b=[geo(r[rng.integers(0,len(r),len(r))]) for _ in range(5000)]
    a=np.array([x[1] for x in R['gptq'][w]]); c=np.array([x[1] for x in R[N][w]])
    print(f"{w}: gap edited/gptq {geo(r):.3f} (95% {np.percentile(b,2.5):.3f}-{np.percentile(b,97.5):.3f}), closer in {(r<1).sum()}/{len(r)} datasets, {(c<a).mean():.0%} of windows; worse: {[(k,round(float(x),2)) for k,x in zip(K,r) if x>=1]}")
    if w=='new': [print(f"   {k:<26} int4 {i[k]['gap']:.3f} gptq {g[k]['gap']:.3f} edited {e[k]['gap']:.3f} | width gptq {g[k]['width']:.3f} edited {e[k]['width']:.3f}") for k in sorted(K,key=lambda k:-g[k]['gap'])]
f='/home/x-sgoel6/ba/tsfm-quantization/playground/results/scores_gifteval_pretrain_unused.csv'; Q={}
for r in csv.DictReader(open(f)): Q.setdefault(r['model'],{})[r['dataset']]=(float(r['MASE']),float(r['WQL']))
o=np.array([Q['original'][k] for k in Q['original']])
for n in Q:
    v=np.array([Q[n][k] for k in Q['original']])/o-1; print(f"play.py {n:<22} MASE mean {v[:,0].mean():+.2%} |change| {np.abs(v[:,0]).mean():.2%}  WQL mean {v[:,1].mean():+.2%} |change| {np.abs(v[:,1]).mean():.2%} worst {v.max(0).round(4).tolist()}")
