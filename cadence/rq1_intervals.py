"""Error saved by N-BEATS relative to persistence, with its bootstrap interval, for every source, target and lead time (RQ1).
  python rq1_intervals.py ANALYSIS
Reads participants.csv, writes rq1_intervals.csv. Resampling as in analyze.py, with 10,000 resamples."""
import sys
from pathlib import Path
import pandas as pd
from analyze import ORDER, boot, ci

A = Path(sys.argv[1]); p = pd.read_csv(A / "participants.csv", dtype={"pid": str}); out = []
for (s, h), g in p.groupby(["source", "horizon"]):
    for i, t in enumerate(ORDER):
        b = boot(g[g.target == t].sort_values("pid")[["persistence", "nbeats"]].values, 100 + i, 10_000); m, lo, hi = ci(b[:, 0] - b[:, 1]); out.append(dict(source=s, horizon=h, target=t, saved=m, lo=lo, hi=hi))
q = pd.DataFrame(out); q.to_csv(A / "rq1_intervals.csv", index=False)
q["better"] = ["N-BEATS" if l > 0 else "persistence" if u < 0 else "undecided" for l, u in zip(q.lo, q.hi)]; print(q.pivot_table(index=["source", "horizon"], columns="target", values="better", aggfunc="first")[ORDER].to_string())
