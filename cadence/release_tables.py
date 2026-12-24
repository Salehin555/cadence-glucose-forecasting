"""Aggregated files that let a reader check numbers of the text that the other scripts do not write.  python release_tables.py RESULTS ANALYSIS [FIRST_ANALYSIS]
origins, better_expert_counts, individuals, weights, seeds_shanghai, single_seed_worst_case, regret_three_forecasters, and first_run_worst_case (summary of the run before the audit)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]
R, A = Path(sys.argv[1]), Path(sys.argv[2]); rd = lambda q: pd.concat(pd.read_csv(f) for f in sorted(R.glob(q))); save = lambda d, n: (d.round(4).to_csv(A / f"{n}.csv", index=False), print(f"\n{n}"), print(d.round(3).to_string() if len(d) < 60 else d.round(3).head(8).to_string()))
w = rd("followup/weights_*.csv"); o = w[(w.source == "GLAM") & (w.seed == 0) & (w.horizon == 15)][["target", "origins", "scored"]]; save(o.assign(share_scored=o.scored / o.origins), "origins")
save(w.groupby(["source", "target", "horizon"])[["prior", "alpha"]].mean().reset_index().rename(columns=dict(prior="fixed_blend_weight", alpha="mean_weight_of_online_router")), "weights")
p = pd.read_csv(A / "participants.csv", dtype={"pid": str}); r = p[p.source != p.target]
q = r[r.source.isin(T1)].groupby(["target", "horizon", "pid"])[["persistence", "nbeats"]].mean().reset_index(); q["group"] = np.where(q.target == "GLAM", "GLAM", "Diabetes")
save(q.groupby(["group", "horizon"]).apply(lambda v: pd.Series(dict(participants=len(v), persistence_better=int((v.persistence < v.nbeats).sum()), nbeats_better=int((v.nbeats < v.persistence).sum()))), include_groups=False).reset_index(), "better_expert_counts")
b = r[["persistence", "nbeats"]].min(axis=1); O = []
for m in ("persistence", "nbeats", "fixed_blend", "online_router"):
    for h in (15, 30, 60): y = (r[m] - b)[r.horizon == h]; O.append(dict(method=m, horizon=h, pairs=len(y), median=y.median(), q90=y.quantile(.9), q95=y.quantile(.95), q99=y.quantile(.99), max=y.max()))
save(pd.DataFrame(O), "individuals")
m = rd("metrics_*.csv"); s = m[(m.source == "Shanghai") & m.method.isin(["persistence", "nbeats"])].pivot_table(index=["target", "horizon", "seed"], columns="method", values="mae_patient"); s = (s.persistence - s.nbeats).unstack("seed"); s.columns = [f"seed{c}" for c in s]; save(s.reset_index(), "seeds_shanghai")
u = m[(m.source != "POOLED") & (m.source != m.target)].pivot_table(index=["source", "seed", "target", "horizon"], columns="method", values="mae_patient"); u = u[["persistence", "nbeats", "fixed_blend", "online_router"]].sub(u[["persistence", "nbeats"]].min(axis=1), axis=0); save(u.groupby(["source", "seed", "horizon"]).max().reset_index(), "single_seed_worst_case")
c = pd.read_csv(A / "cells.csv"); v = c[c.source != c.target].pivot_table(index=["source", "target", "horizon"], columns="method", values="mae"); ref = v[["persistence", "nbeats", "nbeats_pooled"]].min(axis=1); g = v.sub(ref, axis=0).groupby(["source", "horizon"]).max(); K = ["persistence", "nbeats", "nbeats_pooled", "fixed_blend", "online_router"]
save(pd.concat([g.groupby("horizon")[K].max().assign(sources="all seven"), g.drop("GLAM", level="source").groupby("horizon")[K].max().assign(sources="six diabetes cohorts")]).reset_index(), "regret_three_forecasters")
if len(sys.argv) > 3: f = pd.read_csv(Path(sys.argv[3]) / "summary.csv"); f = f.pivot_table(index=["method", "horizon"], columns="source", values="worst"); save(f.assign(maximum=f.max(axis=1)).reset_index(), "first_run_worst_case")
