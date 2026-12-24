"""Tables from the per-participant errors written by run_study.py.
  python analyze.py RESULTS OUT [main_source]
Errors are averaged over seeds within participant, then over participants within cohort.
Regret = MAE minus the better of persistence and N-BEATS in that cohort (that choice is redone in every resample).
Summaries over cohorts use targets other than the source; the source cohort itself is reported separately."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ORDER = ["Shanghai", "Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2", "GLAM"]
ROUTERS = ["fixed_blend", "gate_source_only", "gate_target_unseen", "online_router", "gate_target_informed"]
LEARNED = ["linear_ar", "dlinear", "lstm", "patchtst", "nbeats_pooled"]
METHODS = ["persistence", "nbeats"] + LEARNED + ROUTERS
NAME = dict(persistence="Persistence", nbeats="N-BEATS", linear_ar="Linear AR", dlinear="DLinear", lstm="LSTM", patchtst="PatchTST", nbeats_pooled="Pooled N-BEATS",
            fixed_blend="Fixed blend", gate_source_only="Source gate", gate_target_unseen="Unseen-target gate", online_router="Online router", gate_target_informed="Informed gate")
B = 1000


def load(folder):
    f = sorted(Path(folder).glob("patients_*.csv")); d = pd.concat([pd.read_csv(x, dtype={"pid": str}) for x in f])
    m = [c for c in METHODS if c in d]
    d = d.groupby(["source", "target", "horizon", "pid"])[m + ["glucose", "sd"]].mean().reset_index()
    p = d[d.source == "POOLED"][["target", "horizon", "pid", "nbeats_pooled"]]
    return d[d.source != "POOLED"].drop(columns="nbeats_pooled").merge(p, on=["target", "horizon", "pid"], how="left")


def boot(E, seed, B=B):
    """E: participants x methods. Returns (B+1) x methods cohort MAE; row 0 is the estimate."""
    r = np.random.default_rng(seed); n = len(E)
    return np.vstack([E.mean(0)] + [E[r.integers(0, n, n)].mean(0) for _ in range(B)])


def ci(v): return v[0], np.quantile(v[1:], .025), np.quantile(v[1:], .975)


def analyse(d):
    M = [m for m in METHODS if m in d and d[m].notna().any()]; ip, inb = M.index("persistence"), M.index("nbeats"); cell, summ, pair = [], [], []
    for (s, h), g in d.groupby(["source", "horizon"]):
        T = [t for t in ORDER + sorted(set(g.target) - set(ORDER)) if t in set(g.target)]
        # same resampled participants for every source and horizon, so comparisons stay paired
        S = {t: boot(g[g.target == t].sort_values("pid")[M].values, 100 + i) for i, t in enumerate(T)}
        R = {t: v - np.minimum(v[:, ip], v[:, inb])[:, None] for t, v in S.items()}; out = [t for t in T if t != s]
        for t in T:
            for j, m in enumerate(M):
                a, r = ci(S[t][:, j]), ci(R[t][:, j]); cell.append(dict(source=s, horizon=h, target=t, method=m, n=int((g.target == t).sum()), mae=a[0], lo=a[1], hi=a[2], regret=r[0], rlo=r[1], rhi=r[2]))
                for ref in ("persistence", "nbeats", "fixed_blend"):
                    if m in ROUTERS and m != ref: q = ci(S[t][:, j] - S[t][:, M.index(ref)]); pair.append(dict(source=s, horizon=h, target=t, method=m, versus=ref, delta=q[0], lo=q[1], hi=q[2]))
        W = np.stack([R[t] for t in out]); A = np.stack([S[t] for t in out])
        for j, m in enumerate(M):
            w, r, a = ci(W[:, :, j].max(0)), ci(W[:, :, j].mean(0)), ci(A[:, :, j].mean(0)); f = M.index("fixed_blend"); dw = ci(W[:, :, j].max(0) - W[:, :, f].max(0))
            summ.append(dict(source=s, horizon=h, method=m, worst=w[0], wlo=w[1], whi=w[2], worst_cohort=out[int(W[:, 0, j].argmax())], mean_regret=r[0], mlo=r[1], mhi=r[2], mean_mae=a[0], alo=a[1], ahi=a[2], worst_vs_blend=dw[0], dlo=dw[1], dhi=dw[2]))
    return pd.DataFrame(cell), pd.DataFrame(summ), pd.DataFrame(pair)


def main(res, out, src="Shanghai"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); d = load(res); c, s, p = analyse(d)
    for n, x in dict(cells=c, summary=s, pairs=p, participants=d).items(): x.to_csv(out / f"{n}.csv", index=False)
    M = [m for m in METHODS if m in set(c.method)]; T = [t for t in ORDER + sorted(set(c.target) - set(ORDER)) if t in set(c.target)]
    for h in sorted(c.horizon.unique()):
        q = c[(c.source == src) & (c.horizon == h)]; v = q.pivot(index="method", columns="target", values="mae"); z = s[(s.source == src) & (s.horizon == h)].set_index("method")
        L = [r"\begin{tabular}{l" + "r" * len(T) + "rr}", r"\toprule", "Method & " + " & ".join(T) + r" & Mean & Worst regret\\", r"\midrule"]
        best = v.round(2).min()
        for m in M:
            if m in ("linear_ar", "fixed_blend"): L.append(r"\midrule")
            L.append(NAME[m] + " & " + " & ".join((r"\textbf{%.2f}" if round(v.loc[m, t], 2) == best[t] else "%.2f") % v.loc[m, t] for t in T) + f" & {z.mean_mae[m]:.2f} & {z.worst[m]:.2f} [{z.wlo[m]:.2f}, {z.whi[m]:.2f}]" + r"\\")
        (out / f"table_mae_{h}.tex").write_text("\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return c, s, p


if __name__ == "__main__": main(*sys.argv[1:])
