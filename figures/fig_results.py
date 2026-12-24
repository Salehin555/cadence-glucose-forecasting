"""Result figures from analyze.py output, sized for a 129 mm page. python fig_results.py ANALYSIS OUTDIR [main_source]"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from style import *
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cadence")); from analyze import ORDER, METHODS, NAME, ROUTERS
A, OUT = Path(sys.argv[1]), Path(sys.argv[2]); src = sys.argv[3] if len(sys.argv) > 3 else "Shanghai"
c, s, d = (pd.read_csv(A / f"{n}.csv") for n in ("cells", "summary", "participants")); H = sorted(c.horizon.unique())
T = [t for t in ORDER if t in set(c.target)]; M = [m for m in METHODS if m in set(c.method)]
save = lambda f, n: (f.savefig(OUT / f"{n}.pdf", dpi=600), plt.close(f))


def label(a, l, h, x=0, dx=.09): a.text(x, 1.03, l, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom"); a.text(x + dx, 1.03, f"{h} min", transform=a.transAxes, fontsize=9, va="bottom")


def heat(ax, V, lim, fmt, fs, cmap=DIV, big=False):
    ax.imshow(V, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto"); ax.set_xticks(np.arange(-.5, V.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, V.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=1.6); ax.tick_params(which="both", length=0); [x.set_visible(False) for x in ax.spines.values()]
    for (i, j), v in np.ndenumerate(V):
        if np.isfinite(v):
            t = (fmt if abs(v) < 9.95 or not big else "{:.0f}").format(v); t = t[1:] if float(t) == 0 and t[0] == "-" else t
            ax.text(j, i, t.replace("-", "−"), ha="center", va="center", fontsize=fs, color=INK)


# regret by cohort and method, main source
f, ax = plt.subplots(len(H), 1, figsize=(W, 5.3), sharex=True)
for a, h, l in zip(ax, H, "abc"):
    q = c[(c.source == src) & (c.horizon == h)].pivot(index="target", columns="method", values="regret").loc[T, M].values; heat(a, q, np.abs(q).max(), "{:.2f}", 8)
    label(a, l, h, dx=.03); a.set_yticks(range(len(T)), T, color=INK); [a.axvline(x - .5, color=INK, lw=.8) for x in (2, len(M) - len(ROUTERS))]
ax[-1].set_xticks(range(len(M)), [NAME[m] for m in M], rotation=40, ha="right", rotation_mode="anchor", color=INK); f.tight_layout(h_pad=.5, pad=.3); save(f, "fig_regret")

# worst-case regret: one marker per source cohort; values beyond the axis are written at its edge
R = ["persistence", "nbeats"] + ROUTERS; f, ax = plt.subplots(1, len(H), figsize=(W, 2.35), sharey=True); X = 6.6
for a, h, l in zip(ax, H, "abc"):
    for i, m in enumerate(R):
        q = s[(s.horizon == h) & (s.method == m)].set_index("source").worst; a.axhspan(i - .42, i + .42, color=COL[m], alpha=.10, lw=0)
        for t, v in q.items():
            if v > X: a.annotate(f"{v:.1f}", (X, i - .2), xytext=(-20, 0), textcoords="offset points", va="center", ha="right", fontsize=9, arrowprops=dict(arrowstyle="-|>", color=INK, lw=.8, shrinkB=0, shrinkA=1)); continue
            a.plot(v, i + (-.18 if t == src else .2), "D" if t == src else "o", ms=5 if t == src else 4.6, mfc=COL[m], mec=INK if t == src else "white", mew=.8 if t == src else .5, alpha=1 if t == src else .85, zorder=4)
    a.axvline(0, color=INK, lw=.8, dashes=(4, 3), zorder=1); label(a, l, h); a.grid(axis="x"); a.spines["left"].set_visible(False); a.set_xlim(-.35, X); a.set_xticks(range(0, 7, 2))
ax[1].set_xlabel("Worst-case regret (mg/dL)"); ax[0].set_yticks(range(len(R)), [NAME[m] for m in R], color=INK); ax[0].set_ylim(len(R) - .5, -.5); f.tight_layout(w_pad=.8, pad=.3); save(f, "fig_worstcase")

# which expert wins, for every source and target
f, ax = plt.subplots(1, len(H), figsize=(174 / 25.4, 2.45), sharey=True); S = [t for t in T if t in set(c.source)]; I = pd.read_csv(A / "rq1_intervals.csv").set_index(["source", "target", "horizon"])
for a, h, l in zip(ax, H, "abc"):
    q = c[c.horizon == h].pivot_table(index=["source", "target"], columns="method", values="mae"); v = (q.persistence - q.nbeats).unstack().loc[S, T].values
    heat(a, v, 5, "{:.1f}", 8.8, big=True); [a.add_patch(plt.Rectangle((j - .45, i - .43), .9, .86, fill=False, ec=INK, lw=.8, zorder=5)) for i, s_ in enumerate(S) for j, t in enumerate(T) if I.lo[s_, t, h] < 0 < I.hi[s_, t, h]]; label(a, l, h); a.set_xticks(range(len(T)), T, rotation=55, ha="right", rotation_mode="anchor", color=INK)
ax[1].set_xlabel("Target cohort"); ax[0].set_yticks(range(len(S)), S, color=INK, fontsize=8.5); ax[0].set_ylabel("Source cohort"); f.tight_layout(w_pad=.25, pad=.2, rect=(0, 0, .945, 1))
b = ax[-1].get_position(); k = f.add_axes([b.x1 + .012, b.y0, .013, b.height]); k.imshow(np.linspace(5, -5, 256)[:, None], cmap=DIV, vmin=-5, vmax=5, aspect="auto", extent=(0, 1, -5, 5)); k.set_xticks([]); k.yaxis.tick_right(); k.set_yticks([-5, 0, 5], ["≤−5", "0", "≥5"], fontsize=8, color=INK); k.tick_params(length=0, pad=1.5); k.text(.9, 1.03, "mg/dL", transform=k.transAxes, ha="center", va="bottom", fontsize=8, color=INK); [x.set_visible(False) for x in k.spines.values()]; save(f, "fig_sources")

# participant variability against the benefit of the learned expert, averaged over the five trial sources in type 1 diabetes
T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]; f, ax = plt.subplots(1, len(H), figsize=(W, 2.2))
for a, h, l in zip(ax, H, "abc"):
    q = d[d.source.isin(T1) & (d.horizon == h) & (d.target != d.source)].assign(y=lambda v: v.persistence - v.nbeats).groupby(["target", "pid"])[["y", "sd"]].mean().reset_index()
    for ts, n, mk in ((T1[:3] + T1[4:], "Type 1", "o"), (["DCLP5"], "Type 1, children", "s"), (["Shanghai"], "Mostly type 2", "D"), (["GLAM"], "Pregnancy", "^")): k = q.target.isin(ts); a.plot(q.sd[k], q.y[k], mk, ms=3.2, mfc=POP[n.replace("Mostly type", "Type")], mec="none", alpha=.5, label=n, rasterized=True)
    a.axhline(0, color=INK, lw=.8, dashes=(4, 3)); label(a, l, h); a.grid(axis="y"); a.set_yticks([-2, 0, 2, 4, 6][0 if h > 15 else 1:5 if h > 15 else 4])
ax[1].set_xlabel("Standard deviation of the participant's glucose (mg/dL)"); ax[0].set_ylabel("Error saved by N-BEATS\n(mg/dL)")
f.tight_layout(w_pad=.6, pad=.3, rect=(0, 0, 1, .93)); lg = f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, handletextpad=.1, columnspacing=1.4, borderpad=0, markerscale=1.7, bbox_to_anchor=(.55, 1)); [x.set_alpha(1) for x in lg.legend_handles]; save(f, "fig_when")

# error by time since the participant's first forecast (exploratory follow-up)
from pathlib import Path
if Path(f"{sys.argv[1]}/curve.csv").exists():
    k = pd.read_csv(f"{sys.argv[1]}/curve.csv"); f, ax = plt.subplots(1, len(H), figsize=(W, 2.12), sharey=True); lab = ["1", "2", "3", "4", "6", "8", "15"]
    for a, h, l in zip(ax, H, "abc"):
        for g, mk in (("Diabetes", "o"), ("GLAM", "^")):
            q = k[(k.horizon == h) & (k.group == g)].sort_values("bin")
            for v, m in (("blend", "fixed_blend"), ("online", "online_router")): a.plot(q.bin, q[v], ("-" if v == "online" else ":") + mk, color=COL[m], ms=4.2, lw=1.3, mfc=COL[m] if v == "online" else "white", mec=COL[m], mew=.9, label=f"{NAME[m]}, {'diabetes' if g == 'Diabetes' else g}")
            a.plot(q.bin, q.worst, "-" if g == "Diabetes" else "--", color=COL["online_router"], lw=.9, alpha=.6, marker=mk, ms=2.4, mew=0, label=f"Router, worst pair, {'diabetes' if g == 'Diabetes' else g}", zorder=1.5)
        a.axhline(0, color=INK, lw=.8, dashes=(4, 3), zorder=1); label(a, l, h); a.grid(axis="y"); a.set_xticks(range(7), lab, fontsize=8.8)
    ax[1].set_xlabel("Day since the first forecast"); ax[0].set_ylabel("Excess error (mg/dL)"); f.tight_layout(w_pad=.6, pad=.3, rect=(0, 0, 1, .84))
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, handlelength=1.9, handletextpad=.4, columnspacing=.8, borderpad=0, fontsize=8.7, bbox_to_anchor=(.5, 1)); save(f, "fig_time")
