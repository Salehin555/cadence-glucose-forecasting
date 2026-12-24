"""Summary of entries (i) to (m) of the change log.  python analyze_extra.py RESULTS ANALYSIS OUT
Writes extra_summary.csv, extra_cells.csv, extra_late.csv, extra_where.csv and extra_detection.csv to ANALYSIS and tab_main, tab_where, tab_secondary and tab_mae to OUT.
Uses the resampled participants of analyze.py, so every comparison is paired with the main analysis. Stops if the main results are not reproduced."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from analyze import B, METHODS, NAME, ORDER, boot, ci

R, A, O = map(Path, sys.argv[1:4]); H = [15, 30, 60]; K = ["source", "target", "horizon", "pid"]; T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]; LATE = "GLAM-late"; m0 = lambda v, k=2: f"{v:.{k}f}".replace("-0.00", "0.00").replace("-", "$-$")
read = lambda d, n: pd.concat([pd.read_csv(f, dtype={"pid": str}) for f in sorted((R / d).glob(n + "_*.csv"))], ignore_index=True)
SIMPLE = {"half": r"Equal weights", "blend_unseen": "Blend, other cohorts", "sd_source": "SD rule, source", "sd_unseen": "SD rule, other cohorts"}
FEED = {"inverse": r"Inverse-error weights", "leader": "Follow the better expert", "adaptive_ar": "Adaptive linear model", "adaptive_online": "Adaptive linear + router", "pooled_online": "Pooled N-BEATS + router"}
LABEL = {**NAME, **SIMPLE, **FEED}; ROWS = ["persistence", "nbeats", None, "linear_ar", "dlinear", "lstm", "patchtst", "nbeats_pooled", None, *SIMPLE, "fixed_blend", "gate_source_only", "gate_target_unseen", "gate_target_informed", None, "online_router", None, *FEED]

# ---- per participant, averaged over seeds; the main run must be reproduced
x = read("extra", "patients"); assert x.groupby("source").seed.nunique().eq(3).all() and x.source.nunique() == 8, x.groupby("source").seed.nunique()
pool = x[x.source == "POOLED"].groupby(K[1:])[["nbeats_pooled", "pooled_online"]].mean(); e = x[x.source != "POOLED"].drop(columns=["seed", "nbeats_pooled", "pooled_blend", "pooled_online"]).groupby(K).mean()
main = pd.read_csv(A / "participants.csv", dtype={"pid": str}).set_index(K); same = [m for m in METHODS if m in e and m in main]; home = e[e.index.get_level_values(1) != LATE]
gap = (home[same] - main.loc[home.index, same]).abs().max().max(); v = read("followup", "var"); v = v[v.source != "POOLED"].groupby(K)[["inverse", "leader", "online"]].mean(); ad = read("followup", "adaptive").groupby(K).adaptive_ar.mean()
gap2 = (home.adaptive_ar - ad.loc[home.index]).abs().max(); print("largest difference from the main run", gap, "from adaptive.py", gap2); assert len(home) == len(main) and gap < 1e-6 and gap2 < 1e-6
D = home.join(main[["linear_ar", "dlinear", "lstm", "patchtst"]]).join(v[["inverse", "leader"]]).join(pool, on=K[1:]); assert D.notna().all().all(); M = [m for m in ROWS if m] + ["adaptive_blend"]; D = D[M]

# ---- worst-case regret and mean error, paired with the online router and the fixed blend
cells, summ, S = [], [], {}
for (s, h), g in D.groupby(["source", "horizon"]):
    for i, t in enumerate(ORDER): S[s, h, t] = boot(g.xs(t, level="target").reset_index().sort_values("pid")[M].values, 100 + i)
    ip, inb, on, fb = (M.index(m) for m in ("persistence", "nbeats", "online_router", "fixed_blend")); out = [t for t in ORDER if t != s]
    A3 = np.stack([S[s, h, t] for t in out]); W = (A3 - np.minimum(A3[..., ip], A3[..., inb])[..., None]).max(0); Q = A3.mean(0)
    for j, m in enumerate(M):
        w, d, b, a, q = ci(W[:, j]), ci(W[:, j] - W[:, on]), ci(W[:, j] - W[:, fb]), ci(Q[:, j]), ci(Q[:, j] - Q[:, on]); summ.append(dict(source=s, horizon=h, method=m, worst=w[0], wlo=w[1], whi=w[2], vs_online=d[0], olo=d[1], ohi=d[2], vs_blend=b[0], blo=b[1], bhi=b[2], mean_mae=a[0], mae_vs_online=q[0], mlo=q[1], mhi=q[2]))
        for k, t in enumerate(out): c = ci(A3[k, :, j] - A3[k, :, on]); cells.append(dict(source=s, horizon=h, target=t, method=m, mae=A3[k, 0, j], vs_online=c[0], lo=c[1], hi=c[2]))
s = pd.DataFrame(summ); s.to_csv(A / "extra_summary.csv", index=False); pd.DataFrame(cells).to_csv(A / "extra_cells.csv", index=False)
old = pd.read_csv(A / "summary.csv").merge(s, on=["source", "horizon", "method"], suffixes=("_o", "")); assert (old.worst - old.worst_o).abs().max() < 1e-6 and (old.wlo - old.wlo_o).abs().max() < 1e-6
z = s.set_index(["source", "method", "horizon"]); al = s.groupby(["method", "horizon"]).agg(worst=("worst", "max"), mae=("mean_mae", "mean")); al["worst1"] = s[s.source.isin(T1)].groupby(["method", "horizon"]).worst.max(); cnt = s.assign(up=s.olo > 0, dn=s.ohi < 0).groupby("method")[["up", "dn"]].sum(); cb = s.assign(up=s.blo > 0, dn=s.bhi < 0).groupby("method")[["up", "dn"]].sum()
cols = [("Shanghai", "worst"), ("all", "worst1"), ("all", "worst"), ("all", "mae")]; val = lambda m, c, h: z.loc[(c[0], m, h), c[1]] if c[0] != "all" else al.loc[(m, h), c[1]]; MR = [m for m in ROWS if m]; lo = {(c, h): min(round(val(m, c, h), 2) for m in MR) for c in cols for h in H}; L = []
for m in ROWS:
    if m is None: L.append(r"\midrule"); continue
    L.append(LABEL[m] + (r"\textsuperscript{b}" if m in SIMPLE or m in FEED else "") + " & " + " & ".join((r"\textbf{%s}" if round(val(m, c, h), 2) == lo[c, h] else "%s") % m0(val(m, c, h)) for c in cols for h in H) + (" & --" if m == "fixed_blend" else f" & {cb.up[m]}/{cb.dn[m]}") + (" & --" if m == "online_router" else f" & {cnt.up[m]}/{cnt.dn[m]}") + r" \\")
(O / "tab_main.tex").write_text("\n".join(L) + "\n", encoding="utf8")
print(al.worst.unstack().add_prefix("W").join(al.mae.unstack().add_prefix("MAE")).loc[M].round(2).join(cnt).join(cb, rsuffix="_blend").to_string())

# ---- where routing helps: change in MAE by kind of source and target
p = pd.read_csv(A / "pairs.csv"); p = p[(p.method == "online_router") & (p.source != p.target)]
G = [("type1", "Type 1 trial to other diabetes cohort", p.source.isin(T1) & (p.target != "GLAM")), ("odd", "Shanghai or GLAM to diabetes cohort", ~p.source.isin(T1) & (p.target != "GLAM")), ("glam", "Any diabetes cohort to GLAM", p.target == "GLAM")]; L, w = [], []
for key, name, k in G:
    q = p[k]; n = len(q) // 9; L.append(r"\multicolumn{7}{@{}l}{\emph{%s} (%d pairs)} \\" % (name, n))
    for ref in ("persistence", "nbeats", "fixed_blend"):
        r = q[q.versus == ref]; r = {h: r[r.horizon == h] for h in H}; w += [dict(group=key, versus=ref, horizon=h, pairs=n, mean=r[h].delta.mean(), lo=r[h].delta.min(), hi=r[h].delta.max(), better=int((r[h].hi < 0).sum()), worse=int((r[h].lo > 0).sum())) for h in H]
        L.append(r"\quad " + NAME[ref] + " & " + " & ".join(m0(r[h].delta.mean()) for h in H) + " & " + " & ".join(f"{(r[h].hi < 0).sum()}/{(r[h].lo > 0).sum()}" for h in H) + r" \\")
(O / "tab_where.tex").write_text("\n".join(L) + "\n", encoding="utf8"); w = pd.DataFrame(w); w.to_csv(A / "extra_where.csv", index=False); print(w.round(3).to_string())

# ---- later pregnancy: the same models on a second window of the GLAM test participants
q = e.xs(LATE, level="target").join(pool.xs(LATE, level="target"), on=["horizon", "pid"]); LM = [m for m in M if m in q]; q = q[LM]; out = []
for (s_, h), g in q.groupby(["source", "horizon"]):
    if s_ == "GLAM": continue
    b = boot(g.reset_index().sort_values("pid")[LM].values, 200); i = LM.index("persistence")
    for j, m in enumerate(LM): c = ci(b[:, j] - b[:, i]); r = ci(b[:, j] - np.minimum(b[:, i], b[:, LM.index("nbeats")])); out.append(dict(source=s_, horizon=h, method=m, n=len(g), mae=b[0, j], vs_persistence=c[0], lo=c[1], hi=c[2], regret=r[0]))
late = pd.DataFrame(out); late.to_csv(A / "extra_late.csv", index=False); early = D.xs("GLAM", level="target").groupby(["source", "horizon"]).mean().drop("GLAM"); early = early.sub(early[["persistence", "nbeats"]].min(axis=1), axis=0)
u = late.groupby(["method", "horizon"]).agg(mae=("mae", "mean"), worst=("regret", "max")).unstack(); ue = pd.concat({"mae": D.xs("GLAM", level="target").groupby(["source", "horizon"]).mean().drop("GLAM").groupby("horizon").mean().T, "worst": early.groupby("horizon").max().T}, axis=1); print("GLAM late, n =", late.n.unique()); print(u.loc[LM].round(2).to_string()); print("GLAM early"); print(ue.loc[LM].round(2).to_string())

# ---- detection beyond clinical limits: counts are summed over a cohort, rates averaged over seeds, sources and cohorts
d = read("extra", "detection"); d = d[d.source != d.target.replace(LATE, "GLAM")]; d["g"] = d.target.map(lambda t: t if t in ("GLAM", LATE) else "Diabetes"); rate = lambda a, b: np.where(a + b > 0, a / np.maximum(a + b, 1), np.nan)
d["sens"], d["ppv"], d["sens_new"], d["ppv_new"] = rate(d.tp, d.fn), rate(d.tp, d.fp), rate(d.tp_new, d.fn_new), rate(d.tp_new, d.fp_new); d["fp_day"] = d.fp / d.origins * 96; k = ["g", "side", "limit", "horizon", "method"]; V = ["sens", "ppv", "sens_new", "ppv_new", "fp_day"]
z = d.groupby([*k, "target", "source"])[V].mean().groupby([*k, "target"]).mean().groupby(k).mean(); ev = d[(d.method == "persistence") & (d.seed == 0)].drop_duplicates(["target", "side", "limit", "horizon"]).assign(events=lambda v: v.tp + v.fn, events_new=lambda v: v.tp_new + v.fn_new).groupby(k[:-1])[["events", "events_new", "origins", "origins_new"]].sum(); z = z.join(ev, on=k[:-1]); z.reset_index().to_csv(A / "extra_detection.csv", index=False)
print((z.loc[["GLAM", LATE]].drop(180, level="limit")[["sens", "ppv", "sens_new", "ppv_new"]] * 100).round(1).join(z[["events", "events_new"]]).to_string())
sec = pd.read_csv(A / "secondary_all_sources.csv").set_index(["g", "horizon", "method"]); epi = pd.read_csv(A / "episodes.csv").set_index(["group", "limit", "horizon", "method"]); equal = pd.read_csv(A / "limits_matched.csv").set_index(["group", "horizon", "method"]).warned   # from episodes.py --summary and limits.py --summary
SM = ["persistence", "nbeats", "nbeats_pooled", "fixed_blend", "online_router"]; pc = lambda v: "--" if not np.isfinite(v) else f"{100 * v:.1f}"; L = []
for h in H:
    L.append((r"\midrule" + "\n" if L else "") + r"\multicolumn{17}{@{}l}{\textbf{%d min}} \\" % h)
    for m in SM:
        c = []
        for g in ("Diabetes", "GLAM"):
            a, b = sec.loc[(g, h, m)], z.loc[(g, "low", 70, h, m)]; assert abs(a.hypo_sens - b.sens) < 1e-3 and abs(a.hypo_ppv - b.ppv) < 1e-3, (g, h, m, a.hypo_sens, b.sens, a.hypo_ppv, b.ppv)
            c += [f"{a.rmse:.1f}", f"{a.mard:.1f}", pc(a.zoneA), pc(b.sens), pc(b.ppv), pc(epi.warned[g, 70, h, m]), f"{epi.false_week[g, 70, h, m]:.1f}", pc(equal[g, h, m])]
        L.append(NAME[m] + " & " + " & ".join(c) + r" \\")
(O / "tab_secondary.tex").write_text("\n".join(L) + "\n", encoding="utf8")

# ---- MAE by target cohort for the main methods, with the later window of GLAM as an extra column
x = D[D.index.get_level_values(0) != D.index.get_level_values(1)].groupby(["source", "target", "horizon"]).mean().groupby(["horizon", "target"]).mean(); y = q[q.index.get_level_values(0) != "GLAM"].groupby(["source", "horizon"]).mean().groupby("horizon").mean()
TM = ["persistence", "nbeats", "nbeats_pooled", "fixed_blend", "online_router", "adaptive_online"]; L = []
for h in (15, 60):
    V = {m: [x.loc[(h, t), m] for t in ORDER] + [y.loc[h, m]] for m in TM}; best = [min(round(V[m][j], 2) for m in TM) for j in range(8)]; L.append((r"\midrule" + "\n" if L else "") + r"\multicolumn{9}{@{}l}{\textbf{%d min}} \\" % h)
    L += [LABEL[m] + " & " + " & ".join(r"\textbf{%s}" % m0(v) if round(v, 2) == best[j] else m0(v) for j, v in enumerate(V[m])) + r" \\" for m in TM]
(O / "tab_mae.tex").write_text("\n".join(L) + "\n", encoding="utf8")
