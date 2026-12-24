"""Participant-level glucose level and variability per cohort (descriptive, no forecasts). python fig_cohorts.py CSV OUT.pdf"""
import sys, numpy as np, pandas as pd
from style import *
C = {"GLAM": "Pregnancy", "Shanghai": "Mostly type 2", "Replace-BG": "Type 1", "FLAIR": "Type 1", "DCLP3": "Type 1", "DCLP5": "Type 1, children", "IOBP2": "Type 1"}
f, ax = plt.subplots(1, 3, figsize=(W, 2.75), sharey=True); r = np.random.default_rng(0); Y = {c: i for i, c in enumerate(reversed(C))}
for c, y in Y.items():
    d = pd.read_csv(f"{sys.argv[1]}/{c}.csv", dtype={"patient": str}); g = d.groupby("patient").glucose
    q = pd.DataFrame({"m": g.mean(), "s": g.std(), "t": g.apply(lambda v: 100 * v.between(63, 120).mean())}).dropna(); col = POP[COHORT[c]]
    for a, k in zip(ax, "mst"):
        a.plot(q[k], y + r.uniform(-.2, .2, len(q)), "o", ms=2.2, mec="none", mfc=col, alpha=.3, rasterized=True)
        lo, md, hi = np.quantile(q[k], [.25, .5, .75]); a.plot([lo, hi], [y, y], color=INK, lw=1.6, solid_capstyle="round"); a.plot(md, y, "o", ms=5.5, mfc="white", mec=INK, mew=1.2)
    out = {k: int((~q[k].between(*l)).sum()) for k, l in zip("mst", [(60, 315), (0, 115), (0, 100)])}; assert not any(out.values()), (c, out)
    print(c, len(q), q.median().round(1).to_dict())
for a, t, l, x in zip(ax, "abc", ["Mean (mg/dL)", "SD (mg/dL)", "In 63–120 mg/dL (%)"], [(60, 315), (0, 115), (0, 100)]):
    a.set_xlabel(l); a.grid(axis="x"); a.spines["left"].set_visible(False); a.set_xlim(*x)
ax[0].set_yticks(list(Y.values()), [f"{c}\n{C[c]}" for c in Y], color=INK, linespacing=1.15)
tag(ax); f.tight_layout(w_pad=1.2, pad=.3); f.savefig(sys.argv[2], dpi=600)
