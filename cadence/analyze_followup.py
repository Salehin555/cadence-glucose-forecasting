"""Summary of the exploratory analyses.  python analyze_followup.py RESULTS/followup ANALYSIS OUT
Writes tab_sensitivity.tex and tab_experts.tex to OUT and sensitivity.csv, experts.csv, curve.csv and pooled.csv to ANALYSIS.
Stops if the online router, the fixed blend or N-BEATS differ from the main results."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

F, A, O = map(Path, sys.argv[1:4]); H = [15, 30, 60]; read = lambda n, **k: pd.concat([pd.read_csv(f, dtype={"pid": str}) for f in sorted(F.glob(f"{n}_*.csv"))], ignore_index=True)
NAMES = [("online", r"As reported"), ("s10", r"Weaker prior ($\lambda_0=10$)"), ("s250", r"Stronger prior ($\lambda_0=250$)"), ("h1", r"Shorter memory ($\tau=1$ d)"), ("h2", r"Shorter memory ($\tau=2$ d)"), ("h8", r"Longer memory ($\tau=8$ d)"), ("hinf", r"No forgetting"), ("p05", r"Prior weight 0.5"), ("blend", r"Fixed blend")]
V = [n for n, _ in NAMES] + ["inverse", "leader"]; E = ["persistence", "nbeats"]; m0 = lambda v: f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")

v = read("var"); p = v.groupby(["source", "target", "horizon", "pid"])[E + V].mean().reset_index(); print("sources", v.groupby("source").seed.nunique().to_dict())
main = pd.read_csv(A / "participants.csv", dtype={"pid": str}).merge(p, on=["source", "target", "horizon", "pid"], suffixes=("_main", ""))
gap = max((main.online_router - main.online).abs().max(), (main.fixed_blend - main.blend).abs().max(), (main.nbeats_main - main.nbeats).abs().max()); print("rows compared", len(main), "largest difference from the main run", gap)
full = v[v.source != "POOLED"].groupby("source").seed.nunique().eq(3).all() and v.source.nunique() == 8
if full: assert gap < 1e-9, "the follow-up does not reproduce the main run"

c = p[p.source != p.target].groupby(["source", "target", "horizon"])[E + V].mean(); best = c[E].min(axis=1); R = c[V].sub(best, axis=0)
W = R.groupby(["source", "horizon"]).max(); M = c[V].groupby(["source", "horizon"]).mean(); one = W.index.get_level_values(0) != "POOLED"
w, m = W[one].groupby("horizon").max(), M[one].groupby("horizon").mean()
(O / "tab_sensitivity.tex").write_text("\n".join((r"\midrule" + "\n" if n in ("blend",) else "") + t + " & " + " & ".join(m0(x[n][h]) for x in (w, m) for h in H) + r" \\" for n, t in NAMES) + "\n", encoding="utf8")
pd.concat([w.T.add_prefix("w"), m.T.add_prefix("mae")], axis=1).rename_axis("variant").to_csv(A / "sensitivity.csv")
print(pd.concat({"W": w, "MAE": m}, axis=1).T.round(3).to_string())
if "POOLED" in set(p.source):
    q = c.loc["POOLED"].reset_index(); q.to_csv(A / "pooled.csv", index=False); print("POOLED mean MAE\n", M.loc["POOLED"][["blend", "online", "inverse", "leader"]].join(q.groupby("horizon")[E].mean()).round(3).to_string(), "\nPOOLED worst regret\n", W.loc["POOLED"][["blend", "online", "inverse", "leader"]].join((q.set_index(["target", "horizon"])[E].sub(q.set_index(["target", "horizon"])[E].min(axis=1), axis=0)).groupby("horizon").max()).round(3).to_string())

k = read("curve"); k = k[(k.source != k.target) & (k.source != "POOLED")]; k = k.groupby(["source", "target", "horizon", "pid", "bin"])[E + ["blend", "online", "alpha"]].mean().reset_index()
b = c[E].idxmin(axis=1).rename("best").reset_index(); k = k.merge(b, on=["source", "target", "horizon"]); k["ref"] = np.where(k.best == "nbeats", k.nbeats, k.persistence)
k["online_x"], k["blend_x"] = k.online - k.ref, k.blend - k.ref; k["group"] = np.where(k.target == "GLAM", "GLAM", "Diabetes")
u = k.groupby(["group", "horizon", "bin", "source", "target"])[["online_x", "blend_x", "alpha"]].mean(); u = u.groupby(["group", "horizon", "bin"]).agg(online=("online_x", "mean"), worst=("online_x", "max"), blend=("blend_x", "mean"), alpha=("alpha", "mean")); u.reset_index().to_csv(A / "curve.csv", index=False); print(u.round(3).to_string())
a = pd.read_csv(A / "participants.csv"); a = a[a.source != a.target]
for h in H:
    x = a[a.horizon == h]; r = pd.DataFrame({n: x[n] - x[["persistence", "nbeats"]].min(axis=1) for n in ("fixed_blend", "online_router", "gate_target_informed")}); print(h, "excess over the participant's own better expert: 99th percentile", r.quantile(.99).round(2).to_dict(), "max", r.max().round(2).to_dict())

# the same routing with another learned expert: regret against the better of persistence and that expert, unseen targets only
EX = [("linear_ar", "Linear AR"), ("dlinear", "DLinear"), ("lstm", "LSTM"), ("patchtst", "PatchTST"), ("nbeats_direct", "N-BEATS, direct")]
x = read("experts"); x = x[x.source != x.target].groupby(["source", "target", "horizon", "pid"]).mean(numeric_only=True).groupby(["source", "target", "horizon"]).mean(); rows, L = [], []
def add(name, label, base, cols):
    b = base[["p", "e"]].min(axis=1); q = {k: base[k] - b for k in ("p", "e", *cols)}
    w = {k: v.groupby(["source", "horizon"]).max().groupby("horizon").max() for k, v in q.items()}; m = {k: base[k].groupby(["source", "horizon"]).mean().groupby("horizon").mean() for k in ("e", *cols)}
    rows.extend(dict(expert=name, horizon=h, method=k, worst=w[k][h], mae=m[k][h] if k in m else np.nan) for k in w for h in H)
    L.append(label + " & " + " & ".join(m0(w[k][h]) for k in ("e", *cols) for h in H) + r" \\")
add("nbeats", "N-BEATS (main analysis)", c[one_c := c.index.get_level_values(0) != "POOLED"].rename(columns={"persistence": "p", "nbeats": "e"}), ("blend", "online"))
for n, t in EX: add(n, t, x.rename(columns={"persistence": "p", n: "e", n + "|blend": "blend", n + "|online": "online"}), ("blend", "online"))
if "POOLED" in set(p.source): add("pooled", "Pooled N-BEATS", c[~one_c].rename(columns={"persistence": "p", "nbeats": "e"}), ("blend", "online"))
(O / "tab_experts.tex").write_text("\n".join(L) + "\n", encoding="utf8"); e = pd.DataFrame(rows); e.to_csv(A / "experts.csv", index=False); print(e.pivot_table(index=["expert", "method"], columns="horizon", values="worst").round(2).to_string())
T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]; z = x.reset_index(); z = z[z.source.isin(T1)]; z["g"] = np.where(z.target == "GLAM", "GLAM", "Diabetes")
g = pd.concat([z.persistence.sub(z[n]).rename(n) for n, _ in EX], axis=1).groupby([z.g, z.horizon]).agg(["min", "max"]); print("error saved against persistence, type 1 sources\n", g.round(2).to_string())
