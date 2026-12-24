"""Second GLAM window for entry (j) of the change log: test participants only, 28 weeks 0 days to 36 weeks 6 days of gestation.
  python glam_late.py RAW OUT.csv
Gestational age comes from the estimated delivery date recorded at the earliest ultrasound (40 weeks at that date)."""
import sys, zipfile
from pathlib import Path
import pandas as pd
import cadence_causal as cc
from convert_data import parse, window


def table(z, name, **k):
    n = next(x for x in z.namelist() if x.endswith("/" + name))
    with z.open(n) as f: enc = "utf-16" if f.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return pd.read_csv(z.open(n), sep="|", dtype=str, encoding=enc, **k)


def delivery_date(z):
    u = table(z, "GLAMUltrasoundResults.txt", usecols=["PtID", "UltrasoundDt", "EstDeliveryDt"]); u["d"], u["edd"] = (pd.to_datetime(u[c], format="%m/%d/%Y", errors="coerce") for c in ("UltrasoundDt", "EstDeliveryDt"))
    return u.dropna(subset=["edd"]).sort_values("d", kind="stable").groupby("PtID").edd.first()


def main(raw, out):
    keep = []
    with zipfile.ZipFile(Path(raw) / "GLAM/GLAM.zip") as z:
        edd = delivery_date(z)
        for d in table(z, "tblGLAMDeviceCGM.txt", usecols=["PtID", "DeviceDtTm", "Value", "Units"], chunksize=2_000_000):
            keep.append(d[d.PtID.map({p: cc.split_of("GLAM", p) == "test" for p in d.PtID.unique()})])
    d = pd.concat(keep); d = d[d.Units == "mg/dL"]; g = pd.to_numeric(d.Value.replace({"Low": "39", "High": "401", "LOW": "39", "HIGH": "401"}), errors="coerce")
    d = pd.DataFrame(dict(patient=d.PtID, time=parse(d.DeviceDtTm), glucose=g)).dropna()
    week = 40 - (d.patient.map(edd) - d.time).dt.total_seconds() / (7 * 86400); d = d[(week >= 28) & (week < 37)]
    d["glucose"] = d.glucose.clip(upper=401); d = d[d.glucose >= 39].sort_values("time"); d["time"] = d.time.dt.ceil("15min"); d = d.drop_duplicates(["patient", "time"], keep="last")
    d = pd.concat([window(g) for _, g in d.groupby("patient")]); d[["patient", "time", "glucose"]].to_csv(out, index=False)
    print(f"{d.patient.nunique()} participants, median {(d.groupby('patient').size() / 96).median():.1f} days, mean {d.glucose.mean():.1f}, SD {d.glucose.std():.1f} mg/dL")


if __name__ == "__main__": main(*sys.argv[1:3])
