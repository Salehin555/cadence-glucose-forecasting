"""Gestational age and later gestational diabetes in GLAM, entry (n) of the change log.
  python glam_status.py RAW CSV RESULTS ANALYSIS OUT.csv
Prints the gestational weeks covered by the windows of the main analysis and writes counts only: in how many GLAM test participants persistence
had the lower MAE than N-BEATS, averaged over the seeds and the five type 1 diabetes sources, in the main window and in the later one."""
import glob, sys, zipfile
from pathlib import Path
import pandas as pd
from glam_late import delivery_date, table

RAW, CSV, RES, ANA, OUT = map(Path, sys.argv[1:6]); T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]
with zipfile.ZipFile(RAW / "GLAM/GLAM.zip") as z:
    edd = delivery_date(z); gdm = table(z, "GLAMPostDelivery.txt", usecols=["PtID", "GDMDiag"]).set_index("PtID").GDMDiag
w = pd.read_csv(CSV / "GLAM.csv", dtype={"patient": str}, parse_dates=["time"]).groupby("patient").time.agg(["min", "max"]); week = w.apply(lambda v: 40 - (edd.reindex(v.index) - v).dt.total_seconds() / (7 * 86400))
week.quantile([.05, .5, .9, .95]).round(2).rename_axis("quantile").rename(columns=dict(min="week_at_start", max="week_at_end")).to_csv(OUT.with_name("glam_weeks.csv")); print("weeks at the start and end of the window\n", week.quantile([.05, .5, .9, .95]).round(1).to_string(), "\nlater gestational diabetes:", gdm.reindex(w.index).value_counts(dropna=False).to_dict())
main = pd.read_csv(ANA / "participants.csv", dtype={"pid": str}); main = main[main.target == "GLAM"]
late = pd.concat(pd.read_csv(f, dtype={"pid": str}) for f in glob.glob(str(RES / "extra/patients_*.csv"))); late = late[late.target == "GLAM-late"]; R = []
for n, d in (("main", main), ("late", late)):
    q = d[d.source.isin(T1)].groupby(["horizon", "pid"])[["persistence", "nbeats"]].mean().reset_index(); q["gdm"] = q.pid.map(gdm)
    for (h, g), x in q.groupby(["horizon", "gdm"]): R.append(dict(window=n, horizon=h, later_gestational_diabetes=g, participants=len(x), persistence_better=int((x.persistence < x.nbeats).sum())))
R = pd.DataFrame(R); R.to_csv(OUT, index=False); print(R.to_string())
