"""Error as a function of a constant weight, for the graphical abstract. Models trained in the five type 1 diabetes trials, other cohorts as targets.
  python landscape.py --data CSV --forecasts DIR --results RESULTS --analysis ANALYSIS     writes landscape.csv and landscape_router.csv
landscape.csv: MAE above that of the better expert when persistence has the constant weight w, averaged over participants, seeds and source-target pairs.
landscape_router.csv: mean weight and the same excess MAE of the online router and of the fixed blend, and the mean weight by day since the first forecast."""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
import cadence_causal as cc

T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]; W = np.linspace(0, 1, 41)


def cohort(a):
    """MAE(w) of every (source, seed) for one target cohort."""
    data, fc, c = a; g = cc.load(data)[c]; d = cc.build({c: {p: x for p, x in g.items() if cc.split_of(c, p) == "test"}}, 16, cc.DAY, 1, True)[c, "test"]
    sc = ~np.isnan(d["y"]).any(1); y = d["y"][sc].astype(np.float32); k, pid = pd.factorize(d["pid"][sc]); n = np.bincount(k); R = []
    for s in T1:
        if s == c: continue
        for seed in range(3):
            z = np.load(Path(fc) / f"{s}_s{seed}_{c}.npz"); e, u = z["nb"][sc] - y, (z["pers"] - z["nb"])[sc]; assert len(z["nb"]) == len(sc)
            for h, m in enumerate(cc.HORIZONS): R += [(s, seed, c, m, w, (np.bincount(k, np.abs(e[:, h] + np.float32(w) * u[:, h])) / n).mean()) for w in W]
    return pd.DataFrame(R, columns=["source", "seed", "target", "horizon", "w", "mae"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument("--" + n, required=True) for n in ("data", "forecasts", "results", "analysis")]; o = a.parse_args(); A = Path(o.analysis)
    C = T1 + ["Shanghai", "GLAM"]
    cells = A / "landscape_cells.pkl"                                        # kept, so that a second run takes seconds
    if not cells.exists():
        with Pool(4) as p: pd.concat(p.map(cohort, [(o.data, o.forecasts, c) for c in C], chunksize=1)).to_pickle(cells)
    x = pd.read_pickle(cells)
    K = ["source", "target", "horizon"]; x = x.groupby(K + ["w"]).mae.mean().unstack("w"); best = np.minimum(x[0.0], x[1.0]); G = lambda q: q.assign(group=np.where(q.index.get_level_values("target") == "GLAM", "GLAM", "Diabetes")).groupby(["group", "horizon"])
    e = G(x.sub(best, axis=0)).mean(); e.stack().rename("excess").reset_index().rename(columns={"level_2": "w"}).to_csv(A / "landscape.csv", index=False)
    m = pd.concat(pd.read_csv(Path(o.results) / f"metrics_{s}_s{i}.csv") for s in T1 for i in range(3)); m = m[m.source != m.target]; v = m.groupby(K + ["method"])[["alpha", "mae_patient"]].mean().rename(columns={"mae_patient": "mae"})
    for n, w in (("nbeats", 0.0), ("persistence", 1.0)): assert np.allclose(v.xs(n, level="method").mae.reindex(x.index), x[w], atol=2e-3), n
    R = []
    for n in ("fixed_blend", "online_router"):
        q = v.xs(n, level="method"); R.append(G(pd.DataFrame({"weight": q.alpha, "excess": q.mae - best})).mean().reset_index().assign(what=n))
    k = pd.concat(pd.read_csv(Path(o.results) / "followup" / f"curve_{s}_s{i}.csv") for s in T1 for i in range(3)); k = k[k.source != k.target]
    k = k.groupby(K + ["bin", "seed"]).alpha.mean().groupby(K + ["bin"]).mean().unstack("bin"); q = G(k).mean().stack().rename("weight").reset_index(); q.columns = ["group", "horizon", "bin", "weight"]; R.append(q.assign(what="bin " + q.bin.astype(int).astype(str)).drop(columns="bin"))
    r = pd.concat(R); r.to_csv(A / "landscape_router.csv", index=False); print(r[r.horizon == 60].round(3).to_string()); print(e.xs(60, level="horizon").iloc[:, ::4].round(3).to_string())
