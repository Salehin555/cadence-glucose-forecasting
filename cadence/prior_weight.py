"""How much the prior of the online router weighs in practice: lambda divided by the mean squared disagreement of the experts (seed 0).
  python prior_weight.py CSV OUT.csv      sources: the five type 1 diabetes trials"""
import sys
import numpy as np, pandas as pd, torch
import cadence_causal as cc
from run_study import CAP, make, subset

T1 = ["Replace-BG", "FLAIR", "DCLP3", "DCLP5", "IOBP2"]


def main(data, out):
    torch.set_num_threads(4); G = cc.load(data); part = lambda c, s, stride, every=False: cc.build({c: {p: g for p, g in G[c].items() if cc.split_of(c, p) == s}}, 16, cc.DAY, stride, every)[c, s]; test = {c: part(c, "test", 1, True) for c in G}; R = []
    for src in T1:
        m = make("nbeats", subset(part(src, "train", 1), CAP, 0), 16, 10, 0)
        for t, d in test.items():
            if t == src: continue
            p, n = cc.experts(m, d); u2 = pd.DataFrame((p - n) ** 2, columns=list(cc.HORIZONS)).groupby(d["pid"]).mean().mean()        # participants weighted equally
            R += [dict(source=src, target=t, horizon=h, mean_squared_disagreement=u2[h], prior_in_forecasts=1250 / u2[h]) for h in cc.HORIZONS]
    R = pd.DataFrame(R); R.round(3).to_csv(out, index=False); print(R.assign(group=np.where(R.target == "GLAM", "GLAM", "Diabetes")).groupby(["group", "horizon"])[["mean_squared_disagreement", "prior_in_forecasts"]].agg(["min", "median", "max"]).round(1).to_string())


if __name__ == "__main__": main(*sys.argv[1:])
