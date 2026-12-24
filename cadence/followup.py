"""Exploratory analyses, added after the first main results were seen (see the change log in EVALUATION_PLAN.md).
run_study.py calls these functions on the models it has just trained, so they use the same data, splits and seeds."""
import numpy as np, pandas as pd
import cadence_causal as cc

D = cc.DAY
VAR = dict(online=(50, 4 * D), s10=(10, 4 * D), s250=(250, 4 * D), h1=(50, D), h2=(50, 2 * D), h8=(50, 8 * D), hinf=(50, 1e7))
BINS = [0, 1, 2, 3, 5, 7, 14, 1e9]                       # days since the participant's first forecast


def leader(d, pers, nb, prior, halflife=4 * D):
    """1 where persistence has the lower decayed past absolute error, 0 where N-BEATS has; the prior until an outcome is known."""
    A = np.empty_like(pers, dtype=float); lam = np.log(2) / halflife
    for i in cc.by_person(d["pid"]):
        t = d["t"][i]; w = np.exp(lam * (t - t[-1]))
        for h, step in enumerate(cc.HORIZONS.values()):
            y = d["y"][i, h]; ok = np.isfinite(y); e = np.where(ok, np.abs(y - nb[i, h]) - np.abs(y - pers[i, h]), 0)
            g, n = np.r_[0, np.cumsum(w * e)], np.r_[0, np.cumsum(ok)]; k = np.searchsorted(t, t - step, side="right")
            A[i, h] = np.where(n[k] == 0, prior[h], (g[k] > 0).astype(float))
    return A


def inverse_error(d, pers, nb, prior):
    """Weights inversely proportional to each expert's sum of past squared errors (the rule of Wang et al. 2013,
    doi 10.1089/dia.2013.0104), here over every outcome already known; the prior until the first one."""
    A = np.empty_like(pers, dtype=float)
    for i in cc.by_person(d["pid"]):
        t = d["t"][i]
        for h, step in enumerate(cc.HORIZONS.values()):
            y = d["y"][i, h]; ok = np.isfinite(y); k = np.searchsorted(t, t - step, side="right")
            sp, sn = (np.r_[0, np.cumsum(np.where(ok, (y - f[i, h]).astype(float) ** 2, 0))][k] for f in (pers, nb)); z = sp + sn
            A[i, h] = np.where(z > 0, sn / np.where(z > 0, z, 1), prior[h])
    return A


def blend_equal(parts):
    """Fixed blend with every cohort weighted equally. parts: list of (pers, nb, y)."""
    grid = np.linspace(0, 1, 41); L = np.mean([[[np.abs(y[:, h] - a * p[:, h] - (1 - a) * n[:, h]).mean() for a in grid] for h in range(3)] for p, n, y in parts], 0)
    return grid[L.argmin(1)]


def by_pid(pid, F, y, h): return pd.DataFrame({"pid": pid, **{k: np.abs(y[:, h] - f[:, h]) for k, f in F.items()}})


def variants(d, sc, pers, nb, prior, online):
    """Settings of the online router. d holds every origin, sc marks the scored ones. Returns per-participant MAE and error by time."""
    al = {k: online if k == "online" else cc.online_alpha(d, pers, nb, prior, strength=s, halflife=h) for k, (s, h) in VAR.items()}
    al["p05"] = cc.online_alpha(d, pers, nb, np.full(3, .5)); al["leader"] = leader(d, pers, nb, prior); al["inverse"] = inverse_error(d, pers, nb, prior)
    F = {"persistence": pers, "nbeats": nb, "blend": prior * pers + (1 - prior) * nb, **{k: v * pers + (1 - v) * nb for k, v in al.items()}}
    F = {k: f[sc] for k, f in F.items()}; pid, y = d["pid"][sc], d["y"][sc]; t = pd.Series(d["t"][sc])
    b = np.digitize((t - t.groupby(pid).transform("min")) / D, BINS) - 1; V, C = [], []
    for h, mins in enumerate(cc.HORIZONS):
        q = by_pid(pid, F, y, h); V.append(q.groupby("pid").mean().reset_index().assign(horizon=mins))
        C.append(q[["pid", "persistence", "nbeats", "blend", "online"]].assign(bin=b, alpha=online[sc][:, h]).groupby(["pid", "bin"]).mean().reset_index().assign(horizon=mins))
    return pd.concat(V), pd.concat(C)


def other_experts(d, sc, pers, E, priors):
    """The same routing with another learned expert in place of N-BEATS. E: name -> forecasts, priors: name -> fixed blend."""
    F = {"persistence": pers}
    for n, f in E.items():
        a = cc.online_alpha(d, pers, f, priors[n]); F |= {n: f, n + "|blend": priors[n] * pers + (1 - priors[n]) * f, n + "|online": a * pers + (1 - a) * f}
    F = {k: f[sc] for k, f in F.items()}
    return pd.concat(by_pid(d["pid"][sc], F, d["y"][sc], h).groupby("pid").mean().reset_index().assign(horizon=m) for h, m in enumerate(cc.HORIZONS))
