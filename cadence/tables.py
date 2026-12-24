"""LaTeX table bodies for the paper.  python tables.py ANALYSIS RESULTS OUT"""
import sys
from pathlib import Path
import pandas as pd
from analyze import METHODS, NAME, ORDER, ROUTERS

H = [15, 30, 60]; SRC = "Shanghai"; m0 = lambda v, k=2: f"{v:.{k}f}".replace("-0.00", "0.00").replace("-", "$-$")


FEEDBACK = {"inverse": r"Inverse-error weights \cite{wang2013adaptive}", "leader": "Follow the better expert", "adaptive_ar": "Adaptive linear model"}   # exploratory


def feedback(R, s, c):
    """Worst-case regret and mean MAE of the exploratory rules that use the same feedback as the online router, by source."""
    read = lambda n: pd.concat([pd.read_csv(f, dtype={"pid": str}) for f in sorted((R / "followup").glob(n + "_*.csv"))]); k = ["source", "target", "horizon", "pid"]
    v, a = (read(n).groupby(k).mean(numeric_only=True) for n in ("var", "adaptive")); v = v.join(a[["adaptive_ar", "static_ar"]]); v = v[v.index.get_level_values(0) != "POOLED"]; assert v.notna().all().all()
    m = v.groupby(k[:3]).mean(); ref = c.pivot_table(index=k[:3], columns="method", values="mae"); assert (ref.nbeats - m.nbeats).abs().max() < 1e-9 and (ref.linear_ar - m.static_ar).abs().max() < 1e-2, "exploratory and main results differ"
    m = m[m.index.get_level_values(0) != m.index.get_level_values(1)]; r = m.sub(m[["persistence", "nbeats"]].min(axis=1), axis=0); g = ["source", "horizon"]
    x = pd.concat({"worst": r[list(FEEDBACK)].groupby(g).max(), "mean_mae": m[list(FEEDBACK)].groupby(g).mean()}, axis=1).stack(1, future_stack=True).rename_axis([*g, "method"]).reset_index(); return pd.concat([s, x]), m


def rows(f, cols, extra=()):
    """f(method, col) -> number; the lowest value of a column is bold after rounding."""
    ALL = [*METHODS, *extra]; V = {m: [f(m, c) for c in cols] for m in ALL}; lo = [min(round(V[m][j], 2) for m in ALL) for j in range(len(cols))]; L = []
    for m in ALL:
        if m in ("linear_ar", "fixed_blend", "inverse"): L.append(r"\midrule")
        L.append({**NAME, **FEEDBACK}[m] + " & " + " & ".join(r"\textbf{%s}" % m0(v) if round(v, 2) == lo[j] else m0(v) for j, v in enumerate(V[m])) + r" \\")
    return "\n".join(L)


def main(A, R, O):
    A, O = Path(A), Path(O); O.mkdir(parents=True, exist_ok=True); s = pd.read_csv(A / "summary.csv"); c = pd.read_csv(A / "cells.csv"); s, fb = feedback(Path(R), s, c); s.to_csv(A / "summary_with_feedback.csv", index=False); w = lambda n, t: (O / n).write_text(t + "\n", encoding="utf8")
    g = s.set_index(["source", "method", "horizon"]); a = s.groupby(["method", "horizon"]).agg(worst=("worst", "max"), mae=("mean_mae", "mean"))
    w("tab_main.tex", rows(lambda m, k: g.loc[(SRC, m, k[1]), k[2]] if k[0] == "main" else a.loc[(m, k[1]), k[2]], [(b, h, v) for b, vs in (("main", ("worst", "mean_mae")), ("all", ("worst", "mae"))) for v in vs for h in H], FEEDBACK))
    x = c[c.source != c.target].groupby(["horizon", "method", "target"]).mae.mean()
    w("tab_mae.tex", ("\n" + r"\midrule" + "\n").join(r"\multicolumn{%d}{@{}l}{\textbf{%d min}} \\" % (len(ORDER) + 1, h) + "\n" + rows(lambda m, t: x.loc[(h, m, t)], ORDER) for h in H))
    d = pd.concat(pd.read_csv(f) for f in Path(R).glob("metrics_*.csv")); d = d[d.source != d.target]; d["g"] = (d.target == "GLAM").map({True: "GLAM", False: "Diabetes"}); K = ["rmse", "mard", "zoneA", "hypo_sens", "hypo_ppv"]
    q = d.groupby(["g", "horizon", "method", "target", "source"])[K].mean().groupby(["g", "horizon", "method", "target"]).mean().groupby(["g", "horizon", "method"]).mean(); L = []
    for h in H:
        L.append((r"\midrule" + "\n" if L else "") + r"\multicolumn{11}{@{}l}{\textbf{%d min}} \\" % h)
        for m in ("persistence", "nbeats", "nbeats_pooled", "fixed_blend", "online_router", "gate_target_informed"):
            L.append(NAME[m] + " & " + " & ".join(f"{q.loc[(p, h, m), k] * (1 if k in ('rmse', 'mard') else 100):.1f}" for p in ("Diabetes", "GLAM") for k in K) + r" \\")
    w("tab_secondary.tex", "\n".join(L)); q.reset_index().to_csv(A / "secondary_all_sources.csv", index=False)


if __name__ == "__main__": main(*sys.argv[1:4])
