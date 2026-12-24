"""Secondary outcomes and seed-to-seed spread, main source.  python secondary.py RESULTS OUT [main_source]
RMSE, MARD, Clarke zone A and low-glucose detection are pooled over the windows of a cohort, then averaged over seeds.
Mean over the target cohorts other than the source, each cohort weighted equally."""
import sys
from pathlib import Path
import pandas as pd
from analyze import METHODS, NAME, ORDER

COLS = ["rmse", "mard", "zoneA", "hypo_sens", "hypo_ppv"]


def main(res, out, src="Shanghai"):
    d = pd.concat([pd.read_csv(f) for f in sorted(Path(res).glob("metrics_*.csv"))]); out = Path(out); d = d[d.method.isin(METHODS)]
    m = d[d.source.isin([src, "POOLED"])]; a = m.groupby(["horizon", "target", "method"])[COLS + ["mae_patient", "alpha"]].mean().reset_index(); a.to_csv(out / "secondary_cells.csv", index=False)
    g = a[a.target != src].copy(); g["group"] = g.target.map(lambda t: "GLAM" if t == "GLAM" else "Diabetes")
    s = g.groupby(["horizon", "group", "method"])[COLS].mean().reset_index(); s["o"] = s.method.map(METHODS.index); s = s.sort_values(["horizon", "group", "o"]).drop(columns="o"); s.to_csv(out / "secondary.csv", index=False)
    # spread over seeds of the participant-averaged MAE, all sources
    r = d.groupby(["source", "target", "horizon", "method"]).mae_patient.agg(lambda v: v.max() - v.min()).reset_index(name="seed_range"); r.to_csv(out / "seed_range.csv", index=False)
    n = d[(d.source == src) & (d.seed == 0) & (d.horizon == 15) & (d.method == "nbeats")].set_index("target")[["patients", "n"]].loc[ORDER]; n.to_csv(out / "test_windows.csv"); return s, r, n


if __name__ == "__main__":
    s, r, n = main(*sys.argv[1:]); pd.set_option("display.width", 200); print(n.to_string()); print(s.round(3).to_string()); print(r.groupby(["method", "horizon"]).seed_range.max().unstack().round(3).to_string())
