"""Exploratory baseline (h): a linear autoregression that keeps learning from the person.
  python adaptive.py --data CSV --out RESULTS --source Shanghai --seeds 0,1,2
It starts from the coefficients fitted in the source cohort (the linear model of run_study.py) and updates them after every
15-min outcome of the person by recursive least squares with exponential forgetting. It receives the same feedback as the
online router but changes the forecaster itself instead of its weight. The strength of the prior and the half-life are chosen
on development participants of the source cohort. A forecast at t uses outcomes observed up to t only."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
import cadence_causal as cc
from run_study import CAP, make, subset

KS, HL = (50, 500, 5000), (4 * cc.DAY, np.inf)      # prior worth this many source windows; half-life in grid steps
S = max(cc.HORIZONS.values())


def design(ctx):
    """Differences from the last reading and a constant, in the units of the networks. ctx: n x L in mg/dL."""
    z = (ctx - ctx[:, -1:])[:, :-1] / cc.SCALE_SD; return np.c_[z, np.ones(len(z))]


def roll(ctx, w):
    """Recursive forecasts for the lead times. w: n x p coefficients, one row per origin."""
    x = ctx.astype(np.float64).copy(); out = []
    for i in range(1, S + 1):
        p = x[:, -1] + cc.SCALE_SD * np.einsum("ij,ij->i", design(x), w); x = np.c_[x[:, 1:], p]
        if i in cc.HORIZONS.values(): out.append(p)
    return np.stack(out, 1)


def coefficients(d, w0, C, k, hl):
    """Coefficients in use at every origin of d (all origins, unobserved outcomes are NaN). C: mean outer product of a source window.
    Minimises the sum over known outcomes of g^(t-s) (error)^2 + k (w-w0)' C (w-w0)."""
    Z = design(d["ctx"].astype(np.float64)); r = (d["y"][:, 0] - d["ctx"][:, -1]) / cc.SCALE_SD; W = np.empty_like(Z); P = k * C; g = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    for i in cc.by_person(d["pid"]):
        t = d["t"][i]; z, y = Z[i], r[i]; A, b = np.zeros_like(C), np.zeros(len(w0)); last = t[0]; q = 0
        for j in range(len(t)):
            new = False
            while q < j and t[q] + 1 <= t[j]:          # outcome of the forecast issued at t[q] is the reading at t[q]+1
                if np.isfinite(y[q]):
                    f = g ** (t[q] + 1 - last); A = A * f + g * np.outer(z[q], z[q]); b = b * f + g * z[q] * (y[q] - z[q] @ w0); last = t[q] + 1; new = True
                q += 1
            if new or j == 0: w = w0 + np.linalg.solve(A * g ** (t[j] - last) + P, b * g ** (t[j] - last)) if last > t[0] or new else w0
            W[i.start + j] = w
    return W


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", required=True); a.add_argument("--out", required=True); a.add_argument("--source", required=True); a.add_argument("--seeds", default="0,1,2"); o = a.parse_args(); torch.set_num_threads(1)
    G = cc.load(o.data); part = lambda c, s, every: cc.build({c: {p: g for p, g in G[c].items() if cc.split_of(c, p) == s}}, 16, cc.DAY, 1, every)[c, s]
    train, dev = part(o.source, "train", False), part(o.source, "dev", True); test = {c: part(c, "test", True) for c in G}; pats, sets = [], []
    for seed in map(int, o.seeds.split(",")):
        tr = subset(train, CAP, seed); m = make("linear_ar", tr, 16, 0, seed); w0 = m.w.double().numpy(); Z = design(tr["ctx"].astype(np.float64)); C = Z.T @ Z / len(Z) + 1e-8 * np.eye(Z.shape[1]); best = None
        ok = ~np.isnan(dev["y"]).any(1)
        for k in KS:
            for hl in HL:
                e = np.abs(roll(dev["ctx"], coefficients(dev, w0, C, k, hl)) - dev["y"])[ok].mean(); sets.append(dict(source=o.source, seed=seed, k=k, halflife=hl, dev_mae=e))
                if best is None or e < best[0]: best = (e, k, hl)
        for c, d in test.items():
            sc = ~np.isnan(d["y"]).any(1); f = roll(d["ctx"], coefficients(d, w0, C, *best[1:])); q = np.abs(f - d["y"])[sc]; s = np.abs(roll(d["ctx"], np.broadcast_to(w0, (len(f), len(w0)))) - d["y"])[sc]
            for h, mins in enumerate(cc.HORIZONS): pats.append(pd.DataFrame(dict(pid=d["pid"][sc], adaptive_ar=q[:, h], static_ar=s[:, h])).groupby("pid").mean().reset_index().assign(target=c, horizon=mins, source=o.source, seed=seed, k=best[1], halflife=best[2]))
    out = Path(o.out) / "followup"; pd.concat(pats).to_csv(out / f"adaptive_{o.source}.csv", index=False); pd.DataFrame(sets).to_csv(out / f"adaptsettings_{o.source}.csv", index=False); print(o.source, "done", best[1:], flush=True)


if __name__ == "__main__": main()
