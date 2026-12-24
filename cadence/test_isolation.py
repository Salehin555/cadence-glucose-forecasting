"""Checks that nothing about an unseen target reaches its forecasts, and that data preparation uses no later value.  python test_isolation.py
1. The study is run twice on synthetic cohorts. In the second run every training and development participant of the target cohort is replaced
   by random values. The errors in the target's test participants must be identical for every method except the informed gate, which must change.
2. Raw 5-min records go through convert_data.finish twice; in the second pass all values after a cut are replaced. No feature may change up to the cut."""
import contextlib, io, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import cadence_causal as cc, convert_data as cd
from test_causality import synth

HERE = Path(__file__).parent


def isolation(tmp):
    S = dict(Alpha=(150, 45, (1.6, -.65)), Beta=(165, 55, (1.5, -.55)), Target=(98, 14, (.93, 0))); D = {k: synth(30, 4, *v, i) for i, (k, v) in enumerate(S.items())}; r = np.random.default_rng(9)
    T = D["Target"]; other = T.patient.map({p: cc.split_of("Target", p) != "test" for p in T.patient.unique()}).values; T2 = T.copy(); T2.loc[other, "glucose"] = r.uniform(40, 400, other.sum()); out = {}
    for run, t in (("a", T), ("b", T2)):
        f = tmp / run; f.mkdir(); [(t if k == "Target" else d).dropna().to_csv(f / f"{k}.csv", index=False) for k, d in D.items()]
        for s in ("Alpha", "POOLED"): subprocess.run([sys.executable, str(HERE / "run_study.py"), "--data", str(f), "--out", str(tmp / f"out_{run}"), "--source", s, "--epochs", "2", "--gate-epochs", "2"], check=True, capture_output=True, cwd=HERE)
        q = pd.concat(pd.read_csv(x).assign(file=x.name) for x in sorted((tmp / f"out_{run}").glob("patients_*.csv"))); out[run] = q[q.target == "Target"].set_index(["file", "horizon", "pid"]).select_dtypes("number").sort_index()
    gap = (out["a"] - out["b"]).abs().max(); used = gap.pop("gate_target_informed"); assert len(gap) > 10 and gap.max() == 0, gap; assert used > 0
    print(f"target isolation: {len(gap)} columns identical, informed gate changes by up to {used:.2f} mg/dL")


def preparation(tmp, n=40):
    r = np.random.default_rng(3)
    def features(d):
        with contextlib.redirect_stdout(io.StringIO()): cd.finish(d.copy(), tmp, "p")
        t, x = cc.to_grid(pd.read_csv(tmp / "p.csv", dtype={"patient": str}))["p"]; w = cc.windows((None, x), 16, cc.DAY, 1, every=True); return pd.DataFrame(np.c_[w["ctx"], w["feat"]], index=t[w["t"]])
    for _ in range(n):
        m = 45 * 288; t = pd.date_range("2024-01-01 07:00", periods=m, freq="5min"); z = np.cumsum(r.normal(size=m)); z -= pd.Series(z).rolling(200, 1).mean().values; keep = np.ones(m, bool)
        for _ in range(12): s = r.integers(m); keep[s:s + r.integers(50, 900)] = False
        d = pd.DataFrame(dict(patient="p", time=t, glucose=np.clip(140 + 6 * z, 39, 401).round()))[keep].reset_index(drop=True); cut = t[r.integers(12 * 288, 30 * 288)]; e = d.copy(); late = (d.time > cut).values; e.loc[late, "glucose"] = r.uniform(39, 401, late.sum())
        a, b = features(d), features(e); a, b = a[a.index <= cut], b[b.index <= cut]; assert a.index.equals(b.index) and np.array_equal(a.values, b.values)
    print(f"data preparation: {n} records, no origin, context or profile changes when later values change")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t: preparation(Path(t)); isolation(Path(t))
    print("ALL CHECKS PASSED")
