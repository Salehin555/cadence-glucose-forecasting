"""Low-glucose warnings at other warning limits, entry (r) of the change log in EVALUATION_PLAN.md. Needs the forecasts stored by episodes.py --forecasts.
  python limits.py --data CSV --late CSV_LATE --out RESULTS --forecasts DIR --source Shanghai --seed 0      (or --source POOLED)
  python limits.py --summary RESULTS ANALYSIS"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import cadence_causal as cc
from episodes import DI, person

CUTS = np.arange(60, 110.1, 2.5); C70 = 4; T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]; N = ["persistence", "nbeats", "fixed_blend", "online_router", "nbeats_pooled"]


def run(o):
    G = cc.load(o.data); pick = lambda c: {p: g for p, g in G[c].items() if cc.split_of(c, p) == "test"}; late = cc.load(o.late)["GLAM"]; R = []
    T = {c: (cc.build({c: pick(c)}, 16, cc.DAY, 1, True)[c, "test"], pick(c)) for c in G}; T["GLAM-late"] = (cc.build({"GLAM": late}, 16, cc.DAY, 1, True)["GLAM", "test"], late)
    for t, (d, g) in T.items():
        q = np.load(Path(o.forecasts) / f"{o.source}_s{o.seed}_{t}.npz"); a, b, w = q["pers"], q["nb"], q["prior"]
        if o.source == "POOLED": F = {"nbeats_pooled": b}
        else: on = cc.online_alpha(d, a, b, w); F = dict(zip(N, (a, b, w * a + (1 - w) * b, on * a + (1 - on) * b)))
        for i in cc.by_person(d["pid"]):
            p = d["pid"][i.start]; x = g[p][1]; k = d["t"][i]; days = len(k) / cc.DAY
            R += [(t, p, h, n, u, days, *person(x, k, f[i][:, j], 70, step, u)) for j, (h, step) in enumerate(cc.HORIZONS.items()) for n, f in F.items() for u in CUTS]
    out = Path(o.out) / "limits"; out.mkdir(exist_ok=True)
    pd.DataFrame(R, columns=["target", "pid", "horizon", "method", "cut", "days", "episodes", "announced", "warned", "warnings", "false"]).assign(source=o.source, seed=o.seed).to_csv(out / f"limits_{o.source}_s{o.seed}.csv", index=False); print(o.source, o.seed, "done", flush=True)


def at(rate, share, r0):
    """Share of episodes warned at the false-warning rate r0; NaN if no limit reaches it."""
    m = np.maximum.accumulate(rate); return np.interp(r0, m, share, left=np.nan, right=np.nan)


def summary(res, ana, B=1000):
    d = pd.concat([pd.read_csv(f, dtype={"pid": str}) for f in sorted((Path(res) / "limits").glob("limits_*.csv"))]); d = d[d.source != d.target]; d = d[~((d.source == "GLAM") & (d.target == "GLAM-late"))]
    e = pd.concat([pd.read_csv(f, dtype={"pid": str}) for f in sorted((Path(res) / "episodes").glob("episodes_*.csv"))]); K = ["source", "seed", "target", "pid", "horizon", "method"]; C = ["episodes", "announced", "warned", "warnings", "false"]
    z = d[d.cut == 70].merge(e[e.limit == 70], on=K, suffixes=("", "_e")); assert len(z) == (d.cut == 70).sum() and all((z[c] == z[c + "_e"]).all() for c in C); print("agrees with episodes.py at 70 mg/dL:", len(z), "rows")
    curve, match = [], []
    for name, T, S in (("Diabetes", DI, None), ("GLAM", ["GLAM"], None), ("GLAM-late", ["GLAM-late"], None), ("Diabetes, type 1 sources", DI, T1)):
        q = d if S is None else d[d.source.isin(S)]; N_ = [n for n in N if n in set(q.method)]; q = q.groupby(["target", "horizon", "method", "cut", "pid"])[["episodes", "warned", "false", "days"]].mean()
        for h in cc.HORIZONS:
            V = []
            for i, t in enumerate(T):
                a = q.loc[t, h].unstack("pid").reindex(pd.MultiIndex.from_product([N_, CUTS])).values.reshape(len(N_), len(CUTS), 4, -1); I = np.random.default_rng(500 + i).integers(0, a.shape[-1], (B, a.shape[-1])); s = np.stack([a.sum(-1)] + [a[..., j].sum(-1) for j in I])
                with np.errstate(all="ignore"): V.append(np.stack([s[..., 1] / s[..., 0], 7 * s[..., 2] / s[..., 3]], -1))
            warnings.simplefilter("ignore", RuntimeWarning); V = np.nanmean(V, 0)                              # resample, method, limit, (share warned, false per week)
            curve += [dict(group=name, horizon=h, method=n, warning_limit=u, warned=V[0, j, k, 0], false_week=V[0, j, k, 1]) for j, n in enumerate(N_) for k, u in enumerate(CUTS)]
            M = np.array([[at(v[j, :, 1], v[j, :, 0], v[1, C70, 1]) for j in range(len(N_))] for v in V]); D = M - M[:, [1]]; Q = lambda v: np.nanquantile(v[1:], [.025, .975], axis=0)
            U = np.array([[at(v[j, :, 1], CUTS, v[1, C70, 1]) for j in range(len(N_))] for v in V[:1]])[0]
            match += [dict(group=name, horizon=h, method=n, false_week=V[0, 1, C70, 1], limit_needed=U[j], warned=M[0, j], lo=Q(M)[0, j], hi=Q(M)[1, j], minus_nbeats=D[0, j], dlo=Q(D)[0, j], dhi=Q(D)[1, j], not_reached=int(np.isnan(M[1:, j]).sum())) for j, n in enumerate(N_)]
    pd.DataFrame(curve).to_csv(Path(ana) / "limits_curve.csv", index=False); r = pd.DataFrame(match); r.to_csv(Path(ana) / "limits_matched.csv", index=False); print(r.round(3).to_string())


if __name__ == "__main__":
    if "--summary" in sys.argv: summary(*sys.argv[2:4])
    else:
        a = argparse.ArgumentParser(); [a.add_argument("--" + k, required=True) for k in ("data", "late", "out", "forecasts", "source")]; a.add_argument("--seed", type=int, default=0); run(a.parse_args())
