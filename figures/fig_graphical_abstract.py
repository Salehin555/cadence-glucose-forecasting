"""Graphical abstract, 32.93 x 37.63 mm. python fig_graphical_abstract.py ANALYSIS OUT.pdf   (glucose traces are schematic)
Values: largest worst-case regret at 60 min over the five type 1 diabetes trials as source."""
import sys, numpy as np, pandas as pd
from style import *
from matplotlib.patches import FancyBboxPatch
T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]
s = pd.read_csv(f"{sys.argv[1]}/summary.csv"); v = s[(s.horizon == 60) & s.source.isin(T1)].groupby("method").worst.max()
f = plt.figure(figsize=(32.93 / 25.4, 37.63 / 25.4)); fs = 5.4
box = f.add_axes([0, 0, 1, 1]); box.set_xlim(0, 1); box.set_ylim(0, 1); box.axis("off")
for x, y, w, h, c in ((.02, .535, .47, .375, POP["Type 1"]), (.51, .535, .47, .375, POP["Pregnancy"]), (.02, .015, .96, .50, GREEN)): box.add_patch(FancyBboxPatch((x + .02, y + .02), w - .04, h - .04, boxstyle="round,pad=.02,rounding_size=.03", fc=c, alpha=.14, ec="none"))
box.text(.5, .955, "Trained in type 1 diabetes, used in", ha="center", va="center", fontsize=fs + .1)
t = np.linspace(0, 1, 200)
for x, y, c, a, b in ((.05, .5 + .33 * np.sin(8 * t) * (1 - .3 * t) + .08 * np.sin(23 * t), POP["Type 1"], "Diabetes", "N-BEATS\nis better"), (.54, .3 + .05 * np.sin(11 * t) + .02 * np.sin(31 * t), POP["Pregnancy"], "Pregnancy", "Last reading\nis better*")):
    ax = f.add_axes([x, .68, .41, .15]); ax.plot(t, y, color=c, lw=1.2); ax.set_ylim(0, 1); ax.axis("off")
    box.text(x + .205, .865, a, ha="center", va="center", fontsize=fs + .8, fontweight="bold"); box.text(x + .205, .612, b, ha="center", va="center", fontsize=fs, linespacing=.95)
box.text(.5, .465, "Largest excess error at 60 min", ha="center", va="center", fontsize=fs + .3, fontweight="bold")
ax = f.add_axes([.385, .085, .565, .345]); K = [("N-BEATS", "nbeats"), ("Fixed blend", "fixed_blend"), ("Last reading", "persistence"), ("Online router", "online_router")]
for i, (n, k) in enumerate(K): ax.barh(i, v[k], color=COL[k], height=.64); ax.text(v[k] + .12, i, f"{v[k]:.1f}" if v[k] >= .1 else f"{v[k]:.2f}", va="center", fontsize=fs + .3); ax.text(-.15, i, n, va="center", ha="right", fontsize=fs)
ax.invert_yaxis(); ax.set_xlim(0, 1.27 * max(v[k] for _, k in K)); ax.axis("off"); box.text(.5, .055, "mg/dL above the better forecast", ha="center", va="center", fontsize=fs)
f.savefig(sys.argv[2]); print(v.round(3).to_dict())
