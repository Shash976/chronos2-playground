"""Windows from `unused`, and the original model's forecasts for them (the targets).
    python 1_data.py train SEED 500 | val | seen | new | grp       then: python 1_data.py targets NAME..."""
from lib import *
what = sys.argv[1]
if what == 'targets':
    torch.set_float32_matmul_precision('high'); m = base_model()
    with torch.no_grad():
        for w in sys.argv[2:]:
            B = load(w)
            for b in B: b['t'] = out(m, b).cpu() if w == 'grp' else out(m, b).half().cpu()
            torch.save(B, WORK / f'{w}.pt')
    raise SystemExit
ok = lambda x: np.isfinite(x).sum() >= 8
if what == 'grp':                                      # related series forecast together, held-out datasets only
    B = []; rng = np.random.default_rng(7)
    for k in ['PEMS08', 'bdg-2_panther', 'covid_mobility', 'nn5_daily_with_missing', 'nn5_weekly', 'uber_tlc_hourly', 'cdc_fluview_ilinet', 'monash_m3_other']:
        s = Store(k); h = H[s.f]
        for rep in range(3):
            xs = []; ys = []; g = []
            for j in range(6):
                i0 = int(rng.integers(max(1, s.n - 4))); w = [s.get(i) for i in range(i0, min(i0 + 4, s.n))]; L = min(map(len, w))
                if L < h + 24 or any(np.isfinite(x[-L:-h][-1024:]).sum() < 8 for x in w): continue
                xs += [x[-L:-h][-1024:] for x in w]; ys += [x[-h:] for x in w]; g += [j] * len(w)
            if xs: B.append(dict(x=pad(xs), n=math.ceil(h / 16), group=torch.tensor(g), who=[k] * len(xs), y=torch.from_numpy(np.stack(ys)), h=h))
elif what == 'train':
    rng = np.random.default_rng(int(sys.argv[2])); N = int(sys.argv[3]); st = stores(); budget = 1800; low = {'A', 'Q', 'M', 'W'}
    names = [k for k, s in st.items() if 'train' in s.split]; B = []
    med = {k: np.median([len(st[k].get(i)) for i in st[k].split['train'][:9]]) for k in names}
    def aug(x):                                        # a few series become running totals, growth curves or sparse demand
        u = rng.random()
        if u < .08: x = np.nancumsum(x - np.nanmin(x)) if np.isfinite(x).any() else x
        elif u < .14: x = np.nancumsum(x - np.nanmean(x)) if np.isfinite(x).any() else x
        elif u < .18: x = x * np.exp(np.linspace(0, rng.uniform(.5, 4), len(x)))
        elif u < .21 and np.isfinite(x).any(): x = np.where(x > np.nanquantile(x, .7), x, 0 * x)
        return x.astype(np.float32)
    while len(B) < N:
        m = int(np.exp(rng.uniform(np.log(32), np.log(8192))))
        n = int(rng.choice([1, 1, 2, 3, 3]) if m < 200 else rng.choice([1, 2, 3, 3, 3, 8, 16, 30, 45]))
        cand = [k for k in names if med[k] >= m * .6 and (n <= 3 or st[k].f not in low)]
        if not cand: continue
        size = int(np.clip(budget // (math.ceil(m / 16) + 1 + n), 1, 64)); grouped = rng.random() < .15; xs = []; g = []; who = []; tries = 0
        while len(xs) < size and tries < 500:
            tries += 1; k = str(rng.choice(cand)); s = st[k]; tr = s.split['train']
            if grouped:
                c = min(int(rng.integers(2, 7)), len(tr)); i = np.sort(tr)[(rng.integers(len(tr)) + np.arange(c)) % len(tr)]
                ser = [s.get(j) for j in i]; L = min(map(len, ser)); e = int(rng.integers(min(L, max(24, min(L, m) // 2)), L + 1)); w = [x[max(0, e - m):e] for x in ser]
                if all(ok(x) for x in w): xs += w; g += [len(who)] * len(w); who.append(k)
            else:
                x = s.get(rng.choice(tr)); L = len(x); e = int(rng.integers(min(L, max(24, min(L, m) // 2)), L + 1)); x = x[max(0, e - m):e]
                if ok(x): xs.append(aug(x)); who.append(k)
        if xs: B.append(dict(x=pad(xs), n=n, group=torch.tensor(g) if grouped else None, who=who))
    what = f'train_{sys.argv[2]}'
else:
    cap = {'val': 14, 'seen': 24, 'new': 90}[what]; W = []; st = stores()
    for k, s in st.items():
        if what not in s.split: continue
        h = H[s.f]
        for j, i in enumerate(s.split[what][:cap]):
            x = s.get(i); hh = h * 10 if (s.f in 'HT' and j % 3 == 2 and len(x) > 4 * h * 10) else h
            if len(x) <= hh + 16: continue
            c = x[:-hh][-8192:]
            if ok(c): W.append((k, c, x[-hh:], hh))
    B = []
    for hh in sorted({r[3] for r in W}):
        q = sorted([r for r in W if r[3] == hh], key=lambda r: len(r[1])); n = math.ceil(hh / 16); i = 0
        while i < len(q):
            j = i + 1
            while j < len(q) and j - i < 64 and (math.ceil(len(q[j][1]) / 16) + 1 + n) * (j - i + 1) <= 6000: j += 1
            B.append(dict(x=pad([r[1] for r in q[i:j]]), n=n, group=None, who=[r[0] for r in q[i:j]], y=torch.from_numpy(np.stack([r[2] for r in q[i:j]])), h=hh)); i = j
torch.save(B, WORK / f'{what}.pt'); print(what, 'batches', len(B), 'series', sum(len(b['x']) for b in B))
