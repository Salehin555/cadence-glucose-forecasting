"""CADENCE: splits, causal features, N-BEATS, routers and metrics.

Every quantity used to forecast from origin t depends only on readings with time stamp <= t.
`test_causality.py` checks that property. Input: one CSV per cohort, columns patient,time,glucose (mg/dL)."""
import zlib
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn

STEP = pd.Timedelta(minutes=15)
HORIZONS = {15: 1, 30: 2, 60: 4}
DAY = 96
SCALE_MU, SCALE_SD = 140.0, 50.0      # fixed constants: no statistic is fitted on test data


# ---------------------------------------------------------------- data
def to_grid(df):
    """Causal 15-min grid: each grid point holds the last reading in (g-15min, g].
    No interpolation, because interpolating a gap uses the reading after it."""
    out = {}
    df = df.assign(time=pd.to_datetime(df["time"])).dropna()
    df = df[(df.glucose >= 39) & (df.glucose <= 401)]
    for p, g in df.sort_values("time").groupby("patient"):
        s = g.groupby(g.time.dt.ceil("15min")).glucose.last()
        s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq=STEP))
        out[str(p)] = (s.index.values, s.values.astype(np.float32))
    return out


def split_of(cohort, patient):
    """Stable patient-level split: 60% train, 20% dev, 20% test."""
    u = (zlib.crc32(f"{cohort}|{patient}".encode()) % 10_000) / 10_000
    return "train" if u < .6 else "dev" if u < .8 else "test"


FEATS = ["mean", "sd", "cv", "lt63", "lt70", "in63_120", "in70_180", "gt140", "gt180", "absdiff", "log_days"]


def causal_features(x):
    """Expanding statistics; row t uses x[0..t] only."""
    ok = ~np.isnan(x); v = np.where(ok, x, 0).astype(np.float64)
    n = np.maximum(np.cumsum(ok), 1)
    mean = np.cumsum(v) / n
    sd = np.sqrt(np.maximum(np.cumsum(v ** 2) / n - mean ** 2, 0))
    frac = lambda c: np.cumsum(ok & c) / n
    d = np.abs(np.diff(x, prepend=np.nan)); okd = ~np.isnan(d)
    ad = np.cumsum(np.where(okd, d, 0)) / np.maximum(np.cumsum(okd), 1)
    f = np.stack([mean / 100, sd / 50, sd / np.maximum(mean, 1), frac(v < 63), frac(v < 70),
                  frac((v >= 63) & (v <= 120)), frac((v >= 70) & (v <= 180)), frac(v > 140), frac(v > 180),
                  ad / 10, np.log1p(n / DAY)], 1)
    return f.astype(np.float32), np.cumsum(ok)


def windows(series, L, min_hist, stride, every=False):
    """Origins t with a full context and enough history.
    every=False: only origins whose 1, 2 and 4 step targets were all observed (training, tuning and scoring).
    every=True: all of them, with NaN for a target that was not observed (what a system in use would see)."""
    _, x = series; H = max(HORIZONS.values())
    if len(x) < L + H: return None
    f, seen = causal_features(x); ctx = np.lib.stride_tricks.sliding_window_view(x, L)
    pad = np.r_[x, np.full(H, np.nan, x.dtype)]; t = np.arange(L - 1, len(x)); y = np.stack([pad[t + s] for s in HORIZONS.values()], 1)
    good = ~np.isnan(ctx[t - L + 1]).any(1) & (seen[t] >= min_hist)
    if not every: good &= ~np.isnan(y).any(1)
    t = t[good][::stride]
    if not len(t): return None
    return dict(ctx=ctx[t - L + 1].copy(), y=y[good][::stride], feat=f[t], t=t)


def build(grids, L, min_hist, stride, every=False):
    D = {}
    for c, g in grids.items():
        for p, s in g.items():
            w = windows(s, L, min_hist, stride, every)
            if w is None: continue
            d = D.setdefault((c, split_of(c, p)), {k: [] for k in ("ctx", "y", "feat", "t", "pid")})
            for k in ("ctx", "y", "feat", "t"): d[k].append(w[k])
            d["pid"].append(np.full(len(w["t"]), p, dtype=object))
    return {k: {a: np.concatenate(b) for a, b in d.items()} for k, d in D.items()}


def by_person(pid):
    """Slices of consecutive rows that belong to one participant."""
    c = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1, len(pid)]; return [slice(i, j) for i, j in zip(c[:-1], c[1:])]


# ---------------------------------------------------------------- experts
class Block(nn.Module):
    def __init__(s, L, w, out=1):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(L, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU())
        s.back, s.fore = nn.Linear(w, L), nn.Linear(w, out)
    def forward(s, x):
        h = s.f(x); return s.back(h), s.fore(h)


class NBeats(nn.Module):
    """Generic-basis N-BEATS. out=1: next grid point, rolled forward recursively. out=3: the three lead times at once."""
    def __init__(s, L, blocks=6, w=128, out=1):
        super().__init__(); s.out = out; s.b = nn.ModuleList(Block(L, w, out) for _ in range(blocks))
    def forward(s, x):
        last = x[:, -1:]; r = x - last; out = 0
        for b in s.b:
            bc, fc = b(r); r = r - bc; out = out + fc
        return (out + last)[:, 0] if s.out == 1 else out + last


def fit(model, loss_fn, tensors, epochs, bs=512, lr=1e-3, seed=0):
    g = torch.Generator().manual_seed(seed); n = len(tensors[0])
    opt = torch.optim.Adam(model.parameters(), lr)
    for _ in range(epochs):
        for i in torch.randperm(n, generator=g).split(bs):
            opt.zero_grad(); loss_fn(*[a[i] for a in tensors]).backward(); opt.step()
    return model.eval()


def train_nbeats(d, L, epochs, seed):
    torch.manual_seed(seed); m = NBeats(L)
    X = torch.tensor((d["ctx"] - SCALE_MU) / SCALE_SD); Y = torch.tensor((d["y"][:, 0] - SCALE_MU) / SCALE_SD)
    return fit(m, lambda x, y: nn.functional.l1_loss(m(x), y), (X, Y), epochs, seed=seed)


def train_direct(d, L, epochs, seed):
    """N-BEATS with one output per lead time, so that nothing is rolled forward."""
    torch.manual_seed(seed); m = NBeats(L, out=3); X, Y = (torch.tensor((d[k] - SCALE_MU) / SCALE_SD) for k in ("ctx", "y"))
    return fit(m, lambda x, y: nn.functional.l1_loss(m(x), y), (X, Y), epochs, seed=seed)


@torch.no_grad()
def experts(m, d):
    """(persistence, N-BEATS), each n x 3 horizons."""
    x = torch.tensor((d["ctx"] - SCALE_MU) / SCALE_SD); out = []
    if getattr(m, "out", 1) == 3: return np.repeat(d["ctx"][:, -1:], 3, 1), torch.cat([m(c) for c in x.split(8192)]).numpy() * SCALE_SD + SCALE_MU
    for i in range(1, max(HORIZONS.values()) + 1):
        y = torch.cat([m(c) for c in x.split(8192)]); x = torch.cat([x[:, 1:], y[:, None]], 1)
        if i in HORIZONS.values(): out.append(y.numpy() * SCALE_SD + SCALE_MU)
    return np.repeat(d["ctx"][:, -1:], 3, 1), np.stack(out, 1)


# ---------------------------------------------------------------- routers
def fixed_blend(pers, nb, y):
    grid = np.linspace(0, 1, 41)
    return np.array([grid[np.argmin([np.abs(y[:, h] - a * pers[:, h] - (1 - a) * nb[:, h]).mean() for a in grid])] for h in range(3)])


class Gate(nn.Module):
    """Horizon-aware gate on causal patient features: 3 outputs, one alpha per horizon."""
    def __init__(s, d):
        super().__init__(); s.n = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 3), nn.Sigmoid())
    def forward(s, f): return s.n(f)


def train_gate(parts, epochs, seed):
    """parts: list of (feat, pers, nb, y), one per cohort; cohorts are weighted equally."""
    torch.manual_seed(seed)
    F = np.concatenate([p[0] for p in parts]); mu, sd = F.mean(0), F.std(0) + 1e-3
    w = np.concatenate([np.full(len(p[0]), 1 / len(p[0])) for p in parts]); w = w / w.mean()
    T = [torch.tensor(np.concatenate(a).astype(np.float32)) for a in zip(*[p[1:] for p in parts])]
    g = Gate(F.shape[1])
    fit(g, lambda f, w, p, n, y: (w[:, None] * ((g(f) * p + (1 - g(f)) * n - y).abs() / 10)).mean(),
        (torch.tensor((F - mu) / sd), torch.tensor(w.astype(np.float32)), *T), epochs, seed=seed)
    def alpha(f):
        with torch.no_grad(): return g(torch.tensor(np.clip((f - mu) / sd, -8, 8).astype(np.float32))).numpy()
    return alpha


def online_alpha(d, pers, nb, prior, strength=50.0, halflife=4 * DAY):
    """Per-participant weight from that participant's own realised errors. Needs no cohort label.
    At origin t, lead time h, only origins s with s + h <= t and an observed outcome at s + h contribute;
    whether the other lead times were observed plays no role. Ridge-shrunk to `prior`."""
    A = np.empty_like(pers, dtype=np.float64); lam = np.log(2) / halflife; s0 = strength * 25.0
    for i in by_person(d["pid"]):
        t = d["t"][i]; w = np.exp(lam * (t - t[-1])); r = 1 / w                # weights relative to the last row, rescaled to t below
        for h, step in enumerate(HORIZONS.values()):
            u = (pers[i, h] - nb[i, h]).astype(float); v = (d["y"][i, h] - nb[i, h]).astype(float); ok = np.isfinite(v); v = np.where(ok, v, 0)
            cu, cv = np.r_[0, np.cumsum(w * ok * u * v)], np.r_[0, np.cumsum(w * ok * u * u)]
            k = np.searchsorted(t, t - step, side="right")                    # number of earlier origins whose outcome time has passed
            A[i, h] = np.clip((cu[k] * r + s0 * prior[h]) / (cv[k] * r + s0), 0, 1)
    return A


# ---------------------------------------------------------------- metrics
def zone_a(y, p): return (np.abs(p - y) <= .2 * y) | ((y < 70) & (p < 70))


def score(y, p, pid):
    e = np.abs(y - p); low = y < 70; al = p < 70
    pm = pd.Series(e).groupby(pid).mean()
    return dict(mae=e.mean(), mae_patient=pm.mean(), rmse=np.sqrt((e ** 2).mean()), mard=100 * (e / y).mean(), zoneA=zone_a(y, p).mean(),
                hypo_sens=(al & low).sum() / low.sum() if low.any() else np.nan, hypo_ppv=(al & low).sum() / al.sum() if al.any() else np.nan)


def load(folder):
    return {f.stem: to_grid(pd.read_csv(f, dtype={"patient": str})) for f in sorted(Path(folder).glob("*.csv"))}
