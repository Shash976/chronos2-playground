"""Shared code of the 56.edit experiment. Work files go to $WSP_WORK (default: ../work)."""
import collections, json, math, os, pickle, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
PG = HERE.parents[3]                                   # the playground
WORK = Path(os.environ.get('WSP_WORK', HERE.parent / 'work')); WORK.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PG)); sys.dont_write_bytecode = True; os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, torch
import play, pack
U = Path(play.CONFIG['folders']['unused'])
# never used for editing or tuning
HELD = ['monash_m3_monthly', 'monash_m3_quarterly', 'monash_m3_yearly', 'monash_m3_other', 'covid_mobility',
        'nn5_daily_with_missing', 'nn5_weekly', 'PEMS08', 'bdg-2_panther', 'pedestrian_counts', 'uber_tlc_hourly',
        'uber_tlc_daily', 'cdc_fluview_ilinet', 'gfc17_load']
H = {'A': 6, 'Q': 8, 'M': 18, 'W': 8, 'D': 30, 'H': 48, 'T': 48, 'S': 60}
QI = list(range(2, 19, 2)); QL = torch.arange(1, 10) / 10     # the nine quantiles 0.1..0.9 among the model's 21


class Store:
    """One dataset of `unused`, with a fixed split of its series."""
    def __init__(self, name):
        from datasets import load_from_disk
        ds = load_from_disk(str(U / name)); assert ds._indices is None
        self.name = name; self.chunks = ds.data.column('target').chunks
        self.start = np.cumsum([0] + [len(c) for c in self.chunks]); self.n = int(self.start[-1])
        f = ds[0]['freq'].split('-')[0].lstrip('0123456789'); self.f = 'T' if f.startswith(('T', 'min')) else f[0]
        p = np.random.default_rng(1234).permutation(self.n)
        if name in HELD: self.split = {'new': p}
        elif self.n < 5: self.split = {'train': p}
        else:
            a, b = max(1, int(.1 * self.n)), max(1, int(.2 * self.n))
            self.split = {'val': p[:a], 'seen': p[a:a + b], 'train': p[a + b:]}
    def get(self, i):
        c = int(np.searchsorted(self.start, i, side='right') - 1)
        return np.asarray(self.chunks[c][int(i - self.start[c])].values.to_numpy(zero_copy_only=False), np.float32)


def stores(): return {p.parent.name: Store(p.parent.name) for p in sorted(U.glob('*/state.json'))}

def pad(xs):
    L = max(map(len, xs)); o = np.full((len(xs), L), np.nan, np.float32)
    for r, x in zip(o, xs): r[L - len(x):] = x
    return torch.from_numpy(o)

def base_model(dev='cuda'):
    from chronos import BaseChronosPipeline
    m = BaseChronosPipeline.from_pretrained(str(play.resolve(play.MODELS['chronos2_original']['path'])), device_map=dev, dtype=torch.float32).model.eval()
    for q in m.parameters(): q.requires_grad_(False)
    return m

def linears(m): return {n: l for n, l in m.named_modules() if isinstance(l, torch.nn.Linear)}

def out(m, b, dev='cuda'):
    """Forecast in the model's own normalised space: (series, patches, 21 quantiles, 16 steps)."""
    keep = {}; g = b.get('group')
    h = m.output_patch_embedding.register_forward_hook(lambda _, i, o: keep.__setitem__('o', o))
    m(context=b['x'].to(dev), group_ids=None if g is None else g.to(dev), num_output_patches=b['n']); h.remove()
    o = keep['o']; return o.reshape(o.shape[0], o.shape[1], 21, 16)

def load(w): return torch.load(WORK / f'{w}.pt', weights_only=False)

def setw(ls, W):
    with torch.no_grad():
        for k, w in W.items(): ls[k].weight.copy_(w)

def raw(o, x, h):
    """Normalised quantiles -> the series' own units, in double precision (half precision overflows here)."""
    loc = x.nanmean(1, keepdim=True).nan_to_num(0.); sc = (x - loc).square().nanmean(1, keepdim=True).sqrt().nan_to_num(1.)
    sc = torch.where(sc == 0, 1e-5, sc); return torch.sinh(o.double()) * sc[:, None] + loc[:, None], sc[:, 0]

@torch.no_grad()
def evaluate(m, sets, dev='cuda', keep=None):
    """Per window: gap to the original (mean |difference| / the original's 10-90 width), shift, width, WQL parts, median error."""
    rows = []
    for b in sets:
        with torch.autocast('cuda', torch.float16, enabled=dev == 'cuda'): o = out(m, b, dev)
        h = b['h']; f = lambda z: z.float().permute(0, 2, 1, 3).reshape(z.shape[0], 21, -1)[:, :, :h]; o, T = f(o), f(b['t'].to(dev))
        d = (o - T).abs().mean((1, 2)); s = (T[:, 18] - T[:, 2]).mean(1).clamp_min(1e-3); bias = (o - T).mean((1, 2)) / s; wid = (o[:, 18] - o[:, 2]).mean(1) / s
        q, sc = raw(o[:, QI], b['x'].to(dev), h); y = b['y'].to(dev)[:, None]; e = y - q; L = QL.to(dev)[None, :, None]
        l = 2 * torch.maximum(L * e, (L - 1) * e).mean(1)
        v = torch.stack([d / s, bias, wid, l.nansum(1), y[:, 0].abs().nansum(1), (y[:, 0] - q[:, 4]).abs().nanmean(1) / sc], 1).cpu().numpy()
        rows += [(k, *r) for k, r in zip(b['who'], v)]
        if keep is not None: keep.append(q.cpu().numpy())
    return rows

def by_dataset(rows):
    G = collections.defaultdict(list); [G[r[0]].append(r[1:]) for r in rows]; o = {}
    for k, v in G.items():
        v = np.array(v, float); o[k] = dict(gap=v[:, 0].mean(), bias=v[:, 1].mean(), width=v[:, 2].mean(), wql=v[:, 3].sum() / max(v[:, 4].sum(), 1e-9), mae=np.nanmean(v[:, 5]), n=len(v))
    return o

def geo(rows): return float(np.exp(np.mean([np.log(x['gap']) for x in by_dataset(rows).values()])))

def packed(name):
    """codes (-7..7) and scales (rows, groups) of a packed model in models.json"""
    from safetensors import safe_open
    f = safe_open(str(play.resolve(play.MODELS['chronos2_' + name]['packed'])), 'pt'); o = {}
    for k in [k[:-7] for k in f.keys() if k.endswith('::codes')]:
        b = f.get_tensor(k + '::codes'); r, c = map(int, f.get_tensor(k + '::shape'))
        o[k] = (torch.stack([b & 15, b >> 4], 1).reshape(r, c).to(torch.int8) - 7, f.get_tensor(k + '::scales').reshape(r, -1))
    return o

def weight(u, s): return u.float() * s.repeat_interleave(u.shape[1] // s.shape[1], 1)
