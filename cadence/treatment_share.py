"""Share of the readings used that were recorded after randomisation, for the five trials.  python treatment_share.py RAW CSV OUT.csv"""
import sys, zipfile
from pathlib import Path
import pandas as pd
from convert_data import parse

ROSTER = {"Replace-BG": "HPtRoster.txt", "FLAIR": "PtRoster.txt", "DCLP3": "PtRoster_a.txt", "DCLP5": "PtRoster.txt", "IOBP2": "IOBP2PtRoster.txt"}


def main(raw, csv, out):
    R = []
    for c, end in ROSTER.items():
        with zipfile.ZipFile(Path(raw) / c / f"{c}.zip") as z:
            n = [m for m in z.namelist() if m.endswith("/" + end) or m == end]; assert len(n) == 1, n
            enc = "utf-16" if z.open(n[0]).read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"; r = pd.read_csv(z.open(n[0]), sep="|", dtype=str, encoding=enc, encoding_errors="replace")
        rand = pd.Timestamp("2000-01-01") + pd.to_timedelta(pd.to_numeric(r.RandDtDaysAfterEnroll, errors="coerce"), "D") if c == "Replace-BG" else parse(r.RandDt.dropna().str.replace(r"\.\d+$", "", regex=True)).reindex(r.index)
        d = pd.read_csv(Path(csv) / f"{c}.csv", dtype={"patient": str}, parse_dates=["time"]); d["rand"] = d.patient.map(pd.Series(rand.values, index=r.PtID.str.strip())); k = d.dropna(subset=["rand"])
        gap = (k.groupby("patient").time.min() - k.groupby("patient").rand.first()).dt.total_seconds() / 86400
        R.append(dict(cohort=c, participants=d.patient.nunique(), with_date=k.patient.nunique(), readings=len(d), after_randomisation=round((k.time >= k.rand).mean(), 4), median_days_from_randomisation_to_window_start=round(gap.median(), 1), q05=round(gap.quantile(.05), 1), q95=round(gap.quantile(.95), 1)))
    R = pd.DataFrame(R); R.to_csv(out, index=False); print(R.to_string())


if __name__ == "__main__": main(*sys.argv[1:])
