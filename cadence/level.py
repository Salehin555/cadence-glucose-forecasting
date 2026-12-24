"""N-BEATS that also sees the glucose level, entry (q) of the change log in EVALUATION_PLAN.md.
  python level.py --data CSV --out RESULTS --source Shanghai --seed 0 --threads 4
  python level.py --summary RESULTS ANALYSIS
The other learners of the study subtract the last reading; here every block receives it as an additional input."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import cadence_causal as cc, followup as fu
from run_study import CAP, subset


class LevelNBeats(nn.Module):
    out = 1
    def __init__(s, L, blocks=6, w=128): super().__init__(); s.b = nn.ModuleList(cc.Block(L + 1, w) for _ in range(blocks))
    def forward(s, x):
        last = x[:, -1:]; r = x - last; out = 0
        for b in s.b: bc, fc = b(torch.cat([r, last], 1)); r = r - bc[:, :-1]; out = out + fc
        return (out + last)[:, 0]


def run(o):
    torch.set_num_threads(o.threads); G = cc.load(o.data); part = lambda c, s, stride, every=False: cc.build({c: {p: g for p, g in G[c].items() if cc.split_of(c, p) == s}}, 16, cc.DAY, stride, every)[c, s]
    tr = subset(part(o.source, "train", 1), CAP, o.seed); torch.manual_seed(o.seed); X = torch.tensor((tr["ctx"] - cc.SCALE_MU) / cc.SCALE_SD); Y = torch.tensor((tr["y"][:, 0] - cc.SCALE_MU) / cc.SCALE_SD); m = LevelNBeats(16)
    m = cc.fit(m, lambda x, y: nn.functional.l1_loss(m(x), y), (X, Y), 10, seed=o.seed); z = subset(part(o.source, "dev", 2), 60_000, 0); prior = cc.fixed_blend(*cc.experts(m, z), z["y"]); R = []
    for t in G:
        d = part(t, "test", 1, True); pers, nb = cc.experts(m, d); on = cc.online_alpha(d, pers, nb, prior); sc = ~np.isnan(d["y"]).any(1); F = {"persistence": pers, "level": nb, "level_blend": prior * pers + (1 - prior) * nb, "level_online": on * pers + (1 - on) * nb}
        for h, mins in enumerate(cc.HORIZONS): R.append(fu.by_pid(d["pid"][sc], {k: f[sc] for k, f in F.items()}, d["y"][sc], h).groupby("pid").mean().reset_index().assign(target=t, horizon=mins))
    out = Path(o.out) / "followup"; out.mkdir(parents=True, exist_ok=True); pd.concat(R).assign(source=o.source, seed=o.seed).to_csv(out / f"level_{o.source}_s{o.seed}.csv", index=False); print(o.source, o.seed, "done", flush=True)


def summary(res, ana):
    from analyze import ORDER, boot, ci
    K = ["source", "target", "horizon", "pid"]; x = pd.concat([pd.read_csv(f, dtype={"pid": str}) for f in sorted((Path(res) / "followup").glob("level_*.csv"))]); assert x.groupby("source").seed.nunique().eq(3).all() and x.source.nunique() == 7
    x = x.groupby(K)[["persistence", "level", "level_blend", "level_online"]].mean(); main = pd.read_csv(Path(ana) / "participants.csv", dtype={"pid": str}).set_index(K)
    assert len(x) == len(main) and (x.persistence - main.loc[x.index, "persistence"]).abs().max() < 1e-6; x["nbeats"] = main.loc[x.index, "nbeats"]; M = list(x); C, W = [], []
    for (s, h), g in x.groupby(["source", "horizon"]):
        S = {t: boot(g.xs(t, level="target").reset_index().sort_values("pid")[M].values, 100 + i) for i, t in enumerate(ORDER)}; A = np.stack([S[t] for t in ORDER if t != s]); w = (A - np.minimum(A[..., M.index("persistence")], A[..., M.index("level")])[..., None]).max(0)
        for t in ORDER:
            for n, a, b in (("level_minus_persistence", "level", "persistence"), ("level_minus_nbeats", "level", "nbeats"), ("online_minus_persistence", "level_online", "persistence")): d, lo, hi = ci(S[t][:, M.index(a)] - S[t][:, M.index(b)]); C.append(dict(source=s, target=t, horizon=h, difference=n, mean=d, lo=lo, hi=hi))
        for n in ("persistence", "level", "level_blend", "level_online"): d, lo, hi = ci(w[:, M.index(n)]); e = ci(w[:, M.index("level_online")] - w[:, M.index(n)]); W.append(dict(source=s, horizon=h, method=n, worst=d, lo=lo, hi=hi, mean_mae=A[:, 0, M.index(n)].mean(), online_minus=e[0], online_lo=e[1], online_hi=e[2]))
    C, W = pd.DataFrame(C), pd.DataFrame(W); C.to_csv(Path(ana) / "level_cells.csv", index=False); W.to_csv(Path(ana) / "level_summary.csv", index=False)
    print(C[C.difference == "level_minus_persistence"].pivot_table(index=["horizon", "source"], columns="target", values="mean").round(2).to_string()); print(W.round(3).to_string())


if __name__ == "__main__":
    if "--summary" in sys.argv: summary(*sys.argv[2:4])
    else:
        a = argparse.ArgumentParser(); [a.add_argument("--" + k, required=True) for k in ("data", "out", "source")]; a.add_argument("--seed", type=int, default=0); a.add_argument("--threads", type=int, default=4); run(a.parse_args())
