"""Low-glucose episodes, entries (o) and (p) of the change log in EVALUATION_PLAN.md, one (source, seed) cell at a time.
  python episodes.py --data CSV --late CSV_LATE --out RESULTS --source Shanghai --seed 0 --threads 4      (or --source POOLED)
  python episodes.py --summary RESULTS ANALYSIS
Trains the N-BEATS models of run_study.py again with the same seeds and writes counts per participant.
With --forecasts DIR the forecasts are stored in DIR and used again if the script is run a second time."""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
import cadence_causal as cc, followup as fu
from run_study import CAP, cat, make, subset

LIMITS = (70, 63, 54); DI = ["Shanghai", "Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]


def onsets(x, c):
    """Grid indices at which an episode below c starts."""
    n, out, inside = len(x), [], False; lo, hi = x < c, x >= c          # both False where the reading is missing
    for i in range(1, n - 1):
        if inside: inside = not ((hi[i] and hi[i + 1]) or np.isnan(x[i]))
        elif lo[i] and lo[i + 1] and hi[i - 1]: out.append(i); inside = True
    return np.array(out, dtype=int)


def person(x, t, f, c, step, cut=None):
    """x: readings on the grid; t: origins; f: forecasts for t + step. -> episodes with an origin, announced h before the start,
    warned at least once in the hour before the start, warnings, false warnings. A forecast warns if it is below cut (default c)"""
    cut = c if cut is None else cut
    F = np.full(len(x), np.nan); F[t] = f; now = x >= c; on = onsets(x, c); on = on[on >= 4]; s = on - step; s = s[np.isfinite(F[s]) & now[s]]
    w = np.isfinite(F) & now & (np.nan_to_num(F, nan=1e9) < cut); a = np.flatnonzero(w & ~np.r_[False, w[:-1]]); b = np.flatnonzero(w & ~np.r_[w[1:], False])
    false = sum(not (x[i:j + step + 2] < c).any() for i, j in zip(a, b)); near = np.array([w[i - 4:i].any() for i in s + step], dtype=bool)
    return len(s), int((F[s] < cut).sum()), int(near.sum()), len(a), int(false)


def run(o):
    torch.set_num_threads(o.threads); G = cc.load(o.data); C = list(G); pick = lambda c, s: {p: g for p, g in G[c].items() if cc.split_of(c, p) == s}
    part = lambda c, s, stride, every=False: cc.build({c: pick(c, s)}, 16, cc.DAY, stride, every)[c, s]; dev = lambda c: subset(part(c, "dev", 2), 60_000, 0)
    late = {"GLAM": cc.load(o.late)["GLAM"]}; T = {c: (part(c, "test", 1, True), pick(c, "test")) for c in C}; T["GLAM-late"] = (cc.build(late, 16, cc.DAY, 1, True)["GLAM", "test"], late["GLAM"]); pooled = o.source == "POOLED"; R = []; E = []
    keep = lambda t: Path(o.forecasts) / f"{o.source}_s{o.seed}_{t}.npz" if o.forecasts else None
    for held in (C if pooled else [None]):
        goal = [held] + (["GLAM-late"] if held == "GLAM" else []) if pooled else list(T); stored = o.forecasts and all(keep(t).exists() for t in goal)
        if not stored:
            srcs = [c for c in C if c != held] if pooled else [o.source]; m = make("nbeats", cat([subset(part(c, "train", 1), CAP // len(srcs), o.seed) for c in srcs]), 16, 10, o.seed); prior = np.full(3, np.nan)
            if not pooled: z = dev(o.source); prior = cc.fixed_blend(*cc.experts(m, z), z["y"])
        for t in goal:
            d, g = T[t]
            if stored: q = np.load(keep(t)); pers, nb, prior = q["pers"], q["nb"], q["prior"]
            else: pers, nb = cc.experts(m, d)
            if o.forecasts and not stored: Path(o.forecasts).mkdir(parents=True, exist_ok=True); np.savez_compressed(keep(t), pers=pers, nb=nb, prior=prior)
            if pooled: F = {"nbeats_pooled": nb}
            else: on = cc.online_alpha(d, pers, nb, prior); F = {"persistence": pers, "nbeats": nb, "fixed_blend": prior * pers + (1 - prior) * nb, "online_router": on * pers + (1 - on) * nb}
            sc = ~np.isnan(d["y"]).any(1); E += [dict(target=t, horizon=h, method=n, mae=pd.Series(np.abs(f - d["y"])[sc][:, i]).groupby(d["pid"][sc]).mean().mean()) for n, f in F.items() for i, h in enumerate(cc.HORIZONS)]
            for i in cc.by_person(d["pid"]):
                p = d["pid"][i.start]; x = g[p][1]; k = d["t"][i]; days = len(k) / cc.DAY
                for c in LIMITS:
                    for j, (h, step) in enumerate(cc.HORIZONS.items()):
                        for n, f in F.items(): R.append((t, p, c, h, n, days, *person(x, k, f[i][:, j], c, step)))
    out = Path(o.out) / "episodes"; out.mkdir(exist_ok=True); tag = f"{o.source}_s{o.seed}"; info = dict(source=o.source, seed=o.seed)
    pd.DataFrame(E).assign(**info).to_csv(out / f"mae_{tag}.csv", index=False)
    pd.DataFrame(R, columns=["target", "pid", "limit", "horizon", "method", "days", "episodes", "announced", "warned", "warnings", "false"]).assign(**info).to_csv(out / f"episodes_{tag}.csv", index=False); print(tag, "done", flush=True)


def summary(res, ana, B=1000):
    rd = lambda n: pd.concat([pd.read_csv(f, dtype={"pid": str}) for f in sorted((Path(res) / "episodes").glob(f"{n}_*.csv"))]); e = rd("mae"); m = pd.concat([pd.read_csv(f) for f in sorted(Path(res).glob("metrics_*.csv"))])
    q = e.rename(columns=dict(mae="again")).merge(m, on=["source", "seed", "target", "horizon", "method"]); gap = (q.again - q.mae_patient).abs().max(); print("compared with the main run", len(q), "largest difference", gap); assert gap < 1e-3
    d = rd("episodes"); d = d[d.source != d.target]; d = d[~((d.source == "GLAM") & (d.target == "GLAM-late"))]; K = ["episodes", "announced", "warned", "warnings", "false", "days"]; out = []
    d = d.groupby(["target", "limit", "horizon", "method", "pid"])[K].mean()                                   # mean over sources and seeds within a participant
    for (c, h), g in d.groupby(["limit", "horizon"]):
        for name, T in (("Diabetes", DI), ("GLAM", ["GLAM"]), ("GLAM-late", ["GLAM-late"])):
            V, M = [], sorted(g.index.get_level_values("method").unique())
            for i, t in enumerate(T):
                a = np.stack([g.xs((t, c, h, n), level=("target", "limit", "horizon", "method"))[K].sort_index().values for n in M]); I = np.random.default_rng(500 + i).integers(0, a.shape[1], (B, a.shape[1])); s = np.concatenate([a.sum(1)[None], a[:, I].sum(2).transpose(1, 0, 2)])
                with np.errstate(all="ignore"): V.append(np.stack([s[..., 1] / s[..., 0], s[..., 2] / s[..., 0], 1 - s[..., 4] / s[..., 3], 7 * s[..., 4] / s[..., 5]], -1))
            warnings.simplefilter("ignore", RuntimeWarning); V = np.nanmean(V, 0)                                                                                # cohorts weighted equally
            for j, n in enumerate(M):
                r = dict(group=name, limit=c, horizon=h, method=n, episodes=round(sum(g.xs((t, c, h, n), level=("target", "limit", "horizon", "method")).episodes.sum() for t in T)))
                for k, u in enumerate(("sens", "warned", "ppv", "false_week")): r |= {u: V[0, j, k], u + "_lo": np.nanquantile(V[1:, j, k], .025) if np.isfinite(V[1:, j, k]).any() else np.nan, u + "_hi": np.nanquantile(V[1:, j, k], .975) if np.isfinite(V[1:, j, k]).any() else np.nan}
                out.append(r)
    r = pd.DataFrame(out); r.to_csv(Path(ana) / "episodes.csv", index=False); print(r.round(3).to_string())


if __name__ == "__main__":
    if "--summary" in sys.argv: summary(*sys.argv[2:4])
    else:
        a = argparse.ArgumentParser(); [a.add_argument("--" + k, required=True) for k in ("data", "late", "out", "source")]; a.add_argument("--forecasts"); a.add_argument("--seed", type=int, default=0); a.add_argument("--threads", type=int, default=4); run(a.parse_args())
