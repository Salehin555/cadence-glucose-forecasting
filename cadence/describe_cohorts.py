"""Cohort facts stated in the paper: size, glucose, length of record, and the share of DCLP3 readings from the baseline period.
  python describe_cohorts.py RAW CSV"""
import sys, zipfile, pandas as pd
from pathlib import Path


def main(raw, csv):
    raw, csv = Path(raw), Path(csv); D = {f.stem: pd.read_csv(f, dtype={"patient": str}, parse_dates=["time"]) for f in sorted(csv.glob("*.csv"))}
    for c, d in D.items(): print(f"{c}: {d.patient.nunique()} participants, mean {d.glucose.mean():.1f}, SD {d.glucose.std():.1f} mg/dL, median {(d.groupby('patient').size() / 96).median():.1f} days of readings, {len(d):,} readings")
    print("all cohorts:", sum(d.patient.nunique() for d in D.values()), "participants")
    with zipfile.ZipFile(raw / "DCLP3/DCLP3.zip") as z:
        m = next(n for n in z.namelist() if n.endswith("/cgm.txt"))
        with z.open(m) as f: enc = "utf-16" if f.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        with z.open(m) as f: r = pd.read_csv(f, sep="|", dtype=str, usecols=["PtID", "Period", "DataDtTm"], encoding=enc)
    r["time"] = pd.to_datetime(r.DataDtTm, format="%d%b%y:%H:%M:%S", errors="coerce").dt.ceil("15min"); r = r.drop_duplicates(["PtID", "time"], keep="last")
    q = D["DCLP3"].merge(r, left_on=["patient", "time"], right_on=["PtID", "time"], how="left"); print("DCLP3 readings by trial period:", q.Period.value_counts(normalize=True, dropna=False).round(3).to_dict())


if __name__ == "__main__": main(*sys.argv[1:3])
