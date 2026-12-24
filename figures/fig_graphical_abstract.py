"""Graphical abstract, 32.93 x 37.63 mm. python fig_graphical_abstract.py ANALYSIS RESULTS OUT.pdf     (first run landscape.py)
Error landscape 60 min ahead for models trained in the five type 1 diabetes trials. Each thin line is one pair of source and target cohort:
MAE above that of the better expert against a constant weight of the last reading. Dots: the fixed blend and the online router of each pair."""
import sys, numpy as np, pandas as pd
from style import *
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe
A, R, OUT = sys.argv[1:4]; T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]; P = ["source", "target"]; H = 60
x = pd.read_pickle(f"{A}/landscape_cells.pkl"); x = x[x.horizon == H].groupby(P + ["w"]).mae.mean().unstack("w"); best = np.minimum(x[0.0], x[1.0]); e = x.sub(best, axis=0); w = e.columns.to_numpy()
m = pd.concat(pd.read_csv(f"{R}/metrics_{s}_s{i}.csv") for s in T1 for i in range(3)); m = m[(m.source != m.target) & (m.horizon == H)].groupby(["method"] + P)[["alpha", "mae_patient"]].mean()
pts = {k: pd.DataFrame({"w": m.loc[k].alpha, "e": m.loc[k].mae_patient - best}) for k in ("fixed_blend", "online_router")}
glam = e.index.get_level_values("target") == "GLAM"; CP, CD = POP["Pregnancy"], POP["Type 1"]; fs = 5.4
X, Y = 32.93, 37.63; f = plt.figure(figsize=(X / 25.4, Y / 25.4)); box = f.add_axes([0, 0, 1, 1]); box.set_xlim(0, X); box.set_ylim(0, Y); box.axis("off")
halo = [pe.withStroke(linewidth=1.3, foreground="white")]
box.text(X / 2, 34.75, "The better forecast depends\non the population", ha="center", va="center", fontsize=6.3, fontweight="bold", linespacing=1.02)
L, B, WD, HT = 4.7, 10.6, 27.3, 21.2; ax = f.add_axes([L / X, B / Y, WD / X, HT / Y]); ax.set_xlim(-.02, 1.02); ax.set_ylim(-.95, 4.25); ax.patch.set_alpha(0)
q = {g: e[k].mean().to_numpy() for g, k in (("d", ~glam), ("p", glam))}
# the cost of the wrong expert: the area between the two mean curves, fading away from the costly side
for up, lo, c, side in ((q["p"], q["d"], CP, -1), (q["d"], q["p"], CD, 1)):
    area = ax.fill_between(w, lo, up, where=up >= lo, interpolate=True, color="none", lw=0); a_ = .04 + .34 * np.linspace(0, 1, 256)[::side] ** 1.3
    im = ax.imshow(np.dstack([np.full((1, 256), v) for v in mpl.colors.to_rgb(c)] + [a_[None]]), extent=(0, 1, -1.1, 4.25), aspect="auto", zorder=1); im.set_clip_path(area.get_paths()[0], ax.transData)
ax.set_xlim(-.035, 1.02); ax.set_ylim(-1.1, 4.25)
for k, c in ((~glam, CD), (glam, CP)): ax.plot(w, e[k].T.to_numpy(), color=c, lw=.3, alpha=.4, solid_capstyle="round", zorder=2)
ax.plot([0, 1], [0, 0], color=INK, lw=.45, ls=(0, (2.2, 1.8)), zorder=3)
for g, c in (("d", CD), ("p", CP)): ax.plot(w, q[g], color="white", lw=2.3, zorder=4); ax.plot(w, q[g], color=c, lw=1.5, solid_capstyle="round", zorder=5)
mean = {(k, g): v[j].mean() for k, v in pts.items() for g, j in (("d", ~glam), ("p", glam))}
MK = dict(online_router="o", fixed_blend="D")
def ball(x, y, k, s=19):
    s = s if k == "online_router" else .78 * s; ax.scatter([x], [y], s=s, color=COL[k], marker=MK[k], edgecolor="white", linewidth=.5, zorder=8); ax.scatter([x - .010], [y + .055], s=s * .10, color="white", alpha=.75, lw=0, zorder=9)
for (k, g), v in mean.items(): ball(v.w, v.e, k)
a, b = mean["fixed_blend", "p"], mean["online_router", "p"]
ax.add_patch(FancyArrowPatch((a.w + .06, a.e + .18), (b.w - .02, b.e + .32), connectionstyle="arc3,rad=.13", arrowstyle="-|>,head_length=2.2,head_width=1.1", lw=.75, color=INK, shrinkA=0, shrinkB=0, zorder=7, path_effects=halo))
ax.set_yticks([0, 2, 4]); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_linewidth(.5); ax.tick_params(axis="y", length=1.5, width=.5, pad=.8, labelsize=fs)
box.text(1.25, B + HT / 2, "Excess error (mg/dL)", rotation=90, ha="center", va="center", fontsize=fs)
T = lambda x, y, s, **k: ax.text(x, y, s, fontsize=k.pop("fontsize", fs), path_effects=halo, zorder=10, **k)
T(.21, 3.42, "Pregnancy", fontweight="bold", fontsize=5.9); T(1.01, 2.98, "Diabetes", fontweight="bold", fontsize=5.9, ha="right")
T(a.w - .0, a.e - .50, "Fixed\nblend", ha="center", va="top", linespacing=.92); T(1.01, -.68, "Online router", ha="right", va="center"); T(.445, 1.98, "learns from\npast errors", va="center", linespacing=.92)
# the weight scale between the two experts
g0 = mpl.colors.LinearSegmentedColormap.from_list("g", [COL["nbeats"], "#e9e4e0", COL["persistence"]]); x0, x1 = (L + (v + .035) / 1.055 * WD for v in (0, 1))
box.imshow(np.linspace(0, 1, 256)[None], cmap=g0, extent=(x0, x1, 7.15, 9.85), aspect="auto"); box.set_xlim(0, X); box.set_ylim(0, Y); box.text((x0 + x1) / 2 - .9, 8.45, "weight", ha="center", va="center", fontsize=fs, style="italic")
box.text(x0 + .5, 8.45, "N-BEATS", ha="left", va="center", fontsize=fs); box.text(x1 - .5, 8.45, "Last reading", ha="right", va="center", fontsize=fs)
box.text(X / 2, 4.75, "Largest excess in any cohort (mg/dL)", ha="center", va="center", fontsize=fs)
W_ = {k: v.e.max() for k, v in pts.items()}
for x_, k, n in ((3.0, "online_router", "Router"), (18.6, "fixed_blend", "Blend")): box.scatter([x_], [1.95], s=15 if k == "online_router" else 12, color=COL[k], marker=MK[k], lw=0); box.text(x_ + 1.35, 1.92, f"{n} {W_[k]:.2f}", va="center", fontsize=6.3, fontweight="bold")
f.savefig(OUT, dpi=1200); print({k: round(v, 3) for k, v in W_.items()}, {k: v.round(3).to_dict() for k, v in mean.items()})
