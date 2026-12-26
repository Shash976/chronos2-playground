import sys, os, json, math, time
PG='/home/x-sgoel6/ba/tsfm-quantization/playground'; S='/tmp/claude-1000/s/441771237188/scratchpad'
sys.path.insert(0,PG); sys.dont_write_bytecode=True; os.environ.setdefault('HF_HUB_OFFLINE','1')
import numpy as np, torch
from pathlib import Path
U=Path('/home/x-sgoel6/ba/gifteval_pretrain_unused')
HELD=['monash_m3_monthly','monash_m3_quarterly','monash_m3_yearly','monash_m3_other','covid_mobility','nn5_daily_with_missing','nn5_weekly','PEMS08','bdg-2_panther','pedestrian_counts','uber_tlc_hourly','uber_tlc_daily','cdc_fluview_ilinet','gfc17_load']
H={'A':6,'Q':8,'M':18,'W':8,'D':30,'H':48,'T':48,'S':60}
class Store:
    def __init__(self,name):
        from datasets import load_from_disk
        ds=load_from_disk(str(U/name)); assert ds._indices is None
        self.name=name; self.chunks=ds.data.column('target').chunks; self.start=np.cumsum([0]+[len(c) for c in self.chunks]); self.n=int(self.start[-1])
        f=ds[0]['freq'].split('-')[0].lstrip('0123456789'); self.f='T' if f.startswith(('T','min')) else f[0]
        p=np.random.default_rng(1234).permutation(self.n)
        if name in HELD: self.split={'new':p}
        elif self.n<5: self.split={'train':p}
        else:
            a,b=max(1,int(.1*self.n)),max(1,int(.2*self.n)); self.split={'val':p[:a],'seen':p[a:a+b],'train':p[a+b:]}
    def get(self,i):
        c=int(np.searchsorted(self.start,i,side='right')-1); x=self.chunks[c][int(i-self.start[c])].values.to_numpy(zero_copy_only=False)
        return np.asarray(x,np.float32)
def stores(): return {p.parent.name:Store(p.parent.name) for p in sorted(U.glob('*/state.json'))}
def pad(xs,L=None):
    L=L or max(map(len,xs)); o=np.full((len(xs),L),np.nan,np.float32)
    for r,x in zip(o,xs): r[L-len(x):]=x
    return torch.from_numpy(o)
def base_model(dev='cuda'):
    import play
    from chronos import BaseChronosPipeline
    p=BaseChronosPipeline.from_pretrained(str(play.resolve(play.MODELS['original']['path'])),device_map=dev,dtype=torch.float32); m=p.model.eval()
    for q in m.parameters(): q.requires_grad_(False)
    return m
def linears(m): return {n:l for n,l in m.named_modules() if isinstance(l,torch.nn.Linear)}
def out(m,b,dev='cuda'):
    """Forecast quantiles in the model's own normalised space: (B, patches, 21, 16)."""
    keep={}
    h=m.output_patch_embedding.register_forward_hook(lambda _,i,o: keep.__setitem__('o',o))
    g=b.get('group'); r=m(context=b['x'].to(dev),group_ids=None if g is None else g.to(dev),num_output_patches=b['n']); h.remove()
    o=keep['o']; return o.reshape(o.shape[0],o.shape[1],21,16), r.quantile_preds
QI=list(range(2,19,2)); QL=torch.arange(1,10)/10
def load(w): return torch.load(f'{S}/pool/{w}.pt',weights_only=False)
def setw(ls,W):
    with torch.no_grad():
        for k,w in W.items(): ls[k].weight.copy_(w)
@torch.no_grad()
def evaluate(m,sets,dev='cuda',teacher='t'):
    """per window: distance from the original relative to its 10-90 width; WQL parts; median error"""
    rows=[]
    for b in sets:
        with torch.autocast('cuda',torch.float16,enabled=dev=='cuda'): o,q=out(m,b,dev)
        o,q=o.float(),q.float(); T=b[teacher].to(dev).float(); h=b['h']; f=lambda z:z.permute(0,2,1,3).reshape(z.shape[0],21,-1)[:,:,:h]
        o,T=f(o),f(T); d=(o-T).abs().mean((1,2)); s=(T[:,18]-T[:,2]).mean(1).clamp_min(1e-3); bias=(o-T).mean((1,2))/s; wid=(o[:,18]-o[:,2]).mean(1)/s
        x=b['x'].to(dev); loc=x.nanmean(1,keepdim=True).nan_to_num(0.); sc=(x-loc).square().nanmean(1,keepdim=True).sqrt().nan_to_num(1.); sc=torch.where(sc==0,1e-5,sc)
        q=torch.sinh(o[:,QI].double())*sc[:,None]+loc[:,None]; y=b['y'].to(dev)[:,None]; e=y-q; l=2*torch.maximum(QL.to(dev)[None,:,None]*e,(QL.to(dev)[None,:,None]-1)*e).mean(1); sc=sc[:,0]
        v=torch.stack([d/s,bias,wid,l.nansum(1),y[:,0].abs().nansum(1),(y[:,0]-q[:,4]).abs().nanmean(1)/sc],1).cpu().numpy()
        rows+=[(k,*r) for k,r in zip(b['who'],v)]
    return rows
def by_dataset(rows):
    import collections
    G=collections.defaultdict(list); [G[r[0]].append(r[1:]) for r in rows]; o={}
    for k,v in G.items(): v=np.array(v,float); o[k]=dict(gap=v[:,0].mean(),bias=v[:,1].mean(),width=v[:,2].mean(),wql=v[:,3].sum()/max(v[:,4].sum(),1e-9),mae=np.nanmean(v[:,5]),n=len(v))
    return o
def summary(d,ref=None):
    g=np.array([x['gap'] for x in d.values()]); s=f"gap geo {np.exp(np.log(g).mean()):.4f} mean {g.mean():.4f} median {np.median(g):.4f} worst {g.max():.3f}"
    if ref:
        r=np.array([d[k]['wql']/ref[k]['wql'] for k in d]); a=np.array([d[k]['mae']/ref[k]['mae'] for k in d]); s+=f" | WQL vs original {100*(np.exp(np.log(r).mean())-1):+.2f}% MAE {100*(np.exp(np.log(a).mean())-1):+.2f}% worse>1%: {(r>1.01).sum()}/{len(r)}"
    return s
