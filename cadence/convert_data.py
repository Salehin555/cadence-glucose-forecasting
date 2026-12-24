"""Raw public archives -> one CSV per cohort (patient,time,glucose) on the causal 15-min grid.

  python convert_data.py RAW OUT Cohort [Cohort ...]

Window rule, fixed before any forecast was run: at most MAX_DAYS consecutive days per participant. The window
ends on the first day by which 70% of the readings of MAX_DAYS full days have accumulated within MAX_DAYS days, so a
participant without gaps contributes 20 days. If that never happens, the fullest window is used.
It looks only at which readings exist, never at their values.

Out-of-range codes: "Low"/"High" text becomes 39/401. The Tandem file of DCLP5 stores 0 and a separate
HighLowIndicator (1 = high, 2 = low), which becomes 401/39. Numeric values above 401 (Shanghai only) are set to 401."""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

MAX_DAYS = 28
# cohort -> list of files: (name ending, time column, adjusted-time column or None, glucose column, filter column, allowed values)
# If a participant appears in several files, the file with most readings is used (never a mix of device clocks).
SPEC = {
    "FLAIR": [("FLAIRDeviceCGM.txt", "DataDtTm", "DataDtTm_adjusted", "CGM", "Unusuable", {"False"})],
    "DCLP3": [("/cgm.txt", "DataDtTm", None, "CGM", None, None)],
    "DCLP5": [("DCLP5TandemCGMDATAGXB_b.txt", "DataDtTm", "DataDtTm_adjusted", "CGMValue", None, None),   # uses HighLowIndicator
              ("DexcomClarityCGM.txt", "DataDtTm", "DataDtTm_adj", "CGM", None, None)],
    "Replace-BG": [("HDeviceCGM.txt", ("DeviceDtTmDaysFromEnroll", "DeviceTm"), None, "GlucoseValue", "RecordType", {"CGM"})],
    "IOBP2": [("/IOBP2DeviceCGM.txt", "DeviceDtTm", None, "Value", "RecordType", {"CGM"})],
    "GLAM": [("tblGLAMDeviceCGM.txt", "DeviceDtTm", None, "Value", "Units", {"mg/dL"})],
}

IND = {"DCLP5TandemCGMDATAGXB_b.txt": "HighLowIndicator"}


def window(g):
    g = g.sort_values("time"); day = g.time.dt.normalize()
    n = day.value_counts().sort_index(); n = n.reindex(pd.date_range(n.index[0], n.index[-1]), fill_value=0) if (n.index[-1] - n.index[0]).days < 4000 else n
    c = n.rolling(f"{MAX_DAYS}D").sum(); full = MAX_DAYS * 96
    ends = c[c >= .7 * full]; end = ends.index[0] if len(ends) else c.idxmax()
    return g[(day <= end) & (day > end - pd.Timedelta(days=MAX_DAYS))]


def finish(d, out, name):
    d = d.dropna(subset=["patient", "time", "glucose"]); print(f"  {name}: above 401 {int((d.glucose > 401).sum())}, below 39 {int((d.glucose < 39).sum())}")
    d["glucose"] = d.glucose.clip(upper=401); d = d[d.glucose >= 39]
    d = d.sort_values("time"); d["time"] = d.time.dt.ceil("15min")
    d = d.drop_duplicates(["patient", "time"], keep="last")          # last reading in (g-15min, g]
    d = pd.concat([window(g) for _, g in d.groupby("patient")])
    d[["patient", "time", "glucose"]].to_csv(out / f"{name}.csv", index=False)
    per = d.groupby("patient").size() / 96
    print(f"{name}: participants={d.patient.nunique()} median_days={per.median():.1f} mean_glucose={d.glucose.mean():.1f} "
          f"sd={d.glucose.std():.1f} in63_120={((d.glucose >= 63) & (d.glucose <= 120)).mean():.3f}", flush=True)


FORMATS = ["%d%b%y:%H:%M:%S", "%m/%d/%Y %I:%M:%S %p", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M"]


def parse(s):
    """Fast explicit formats; date-only midnight stamps are read as 00:00. Reports what it cannot read."""
    t = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for f in FORMATS + ["%m/%d/%Y", "%Y-%m-%d"]:
        m = t.isna()
        if not m.any(): break
        t[m] = pd.to_datetime(s[m], format=f, errors="coerce")
    if t.isna().any(): print("  unreadable times:", int(t.isna().sum()), s[t.isna()].iloc[:2].tolist(), flush=True)
    return t


def shanghai(raw):
    out = []
    for f in sorted((raw / "Shanghai/x").glob("Shanghai_T?DM/*.xls*")):
        x = pd.read_excel(f, usecols=[0, 1]); x.columns = ["time", "glucose"]
        out.append(x.assign(patient=f.name.split("_")[0]))
    d = pd.concat(out); d["time"] = pd.to_datetime(d.time, errors="coerce"); d["glucose"] = pd.to_numeric(d.glucose, errors="coerce")
    return d


def jaeb(raw, name):
    files = []
    with zipfile.ZipFile(raw / name / f"{name}.zip") as z:
        for end, tcol, adj, gcol, fcol, ok in SPEC[name]:
            m = [n for n in z.namelist() if n.endswith(end)]; assert len(m) == 1, (end, m)
            use = ["PtID", gcol] + (list(tcol) if isinstance(tcol, tuple) else [tcol]) + [c for c in (adj, fcol, IND.get(end)) if c]
            with z.open(m[0]) as f: enc = "utf-16" if f.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
            out = []
            for d in pd.read_csv(z.open(m[0]), sep="|", dtype=str, usecols=use, chunksize=3_000_000, encoding=enc, encoding_errors="replace"):
                if fcol: d = d[d[fcol].isin(ok)]
                g = pd.to_numeric(d[gcol].replace({"Low": "39", "High": "401", "LOW": "39", "HIGH": "401"}), errors="coerce")
                if end in IND: g = g.mask(d[IND[end]] == "1", 401).mask(d[IND[end]] == "2", 39)
                if isinstance(tcol, tuple):
                    t = pd.Timestamp("2000-01-01") + pd.to_timedelta(pd.to_numeric(d[tcol[0]], errors="coerce"), "D") + pd.to_timedelta(d[tcol[1]], errors="coerce")
                else: t = parse(d[tcol].where(d[adj].isna(), d[adj]) if adj else d[tcol])
                r = pd.DataFrame(dict(patient=d.PtID, time=t, glucose=g)).dropna().sort_values("time")
                r = r.assign(k=r.time.dt.ceil("15min")).drop_duplicates(["patient", "k"], keep="last"); out.append(r[["patient", "time", "glucose"]])
            files.append(pd.concat(out).assign(src=end))
    d = pd.concat(files); n = d.groupby(["patient", "src"]).size().sort_values(ascending=False).reset_index().drop_duplicates("patient")
    return d.merge(n[["patient", "src"]], on=["patient", "src"])


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[3:]: finish(shanghai(raw) if c == "Shanghai" else jaeb(raw, c), out, c)
