"""One (source, seed) cell of the study: planned methods, and the exploratory analyses of followup.py on the same models.
  python run_study.py --data CSV --out OUT --source Shanghai --seed 0
  python run_study.py --data CSV --out OUT --source POOLED --seed 0    # leave-one-cohort-out pooling
"""
import argparse, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import cadence_causal as cc, followup as fu

CAP = 200_000


class DLinear(nn.Module):
    def __init__(s, L): super().__init__(); s.a, s.b = nn.Linear(L, 1), nn.Linear(L, 1)
    def forward(s, x):
        l = x[:, -1:]; r = x - l; tr = nn.functional.avg_pool1d(nn.functional.pad(r[:, None], (2, 2), mode="replicate"), 5, 1)[:, 0]
        return (s.a(tr) + s.b(r - tr) + l)[:, 0]


class LSTM(nn.Module):
    def __init__(s, L): super().__init__(); s.r = nn.LSTM(1, 64, batch_first=True); s.o = nn.Linear(64, 1)
    def forward(s, x): l = x[:, -1:]; return (s.o(s.r((x - l)[..., None])[0][:, -1]) + l)[:, 0]


class PatchTST(nn.Module):
    def __init__(s, L, p=4, st=2, d=64):
        super().__init__(); s.p, s.st = p, st; n = (L - p) // st + 1
        s.e = nn.Linear(p, d); s.pos = nn.Parameter(torch.zeros(n, d))
        s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True), 2, enable_nested_tensor=False); s.o = nn.Linear(n * d, 1)
    def forward(s, x): l = x[:, -1:]; return (s.o(s.t(s.e((x - l).unfold(1, s.p, s.st)) + s.pos).flatten(1)) + l)[:, 0]


class Ridge(nn.Module):
    """Linear autoregression on differences from the last value, closed form."""
    def __init__(s, X, y, lam=1.0):
        super().__init__(); l = X[:, -1:]; A = (X - l)[:, :-1].double(); A = torch.cat([A, torch.ones(len(A), 1).double()], 1)
        s.register_buffer("w", torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]).double(), A.T @ (y - l[:, 0]).double()).float())
    def forward(s, x): l = x[:, -1:]; return (x - l)[:, :-1] @ s.w[:-1] + s.w[-1] + l[:, 0]


def make(name, d, L, epochs, seed):
    if name == "nbeats": return cc.train_nbeats(d, L, epochs, seed)
    if name == "nbeats_direct": return cc.train_direct(d, L, epochs, seed)
    X = torch.tensor((d["ctx"] - cc.SCALE_MU) / cc.SCALE_SD); y = torch.tensor((d["y"][:, 0] - cc.SCALE_MU) / cc.SCALE_SD)
    if name == "linear_ar": return Ridge(X, y).eval()
    torch.manual_seed(seed); m = {"dlinear": DLinear, "lstm": LSTM, "patchtst": PatchTST}[name](L)
    return cc.fit(m, lambda a, b: nn.functional.l1_loss(m(a), b), (X, y), epochs, seed=seed)


def subset(d, n, seed):
    if len(d["y"]) <= n: return d
    i = np.sort(np.random.default_rng(seed).choice(len(d["y"]), n, replace=False)); return {k: v[i] for k, v in d.items()}


def cat(ds): return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", required=True); a.add_argument("--out", required=True); a.add_argument("--source", required=True)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--L", type=int, default=16); a.add_argument("--epochs", type=int, default=10)
    a.add_argument("--gate-epochs", type=int, default=10); a.add_argument("--threads", type=int, default=2)
    a.add_argument("--learners", default="nbeats,linear_ar,dlinear,lstm,patchtst,nbeats_direct"); o = a.parse_args()
    torch.set_num_threads(o.threads); out = Path(o.out); out.mkdir(parents=True, exist_ok=True)
    grids = cc.load(o.data); C = list(grids); pick = lambda c, s: {p: g for p, g in grids[c].items() if cc.split_of(c, p) == s}
    part = lambda c, s, stride, every=False: cc.build({c: pick(c, s)}, o.L, cc.DAY, stride, every)[c, s]
    # test[c] holds every origin a system in use would see; only origins with all three targets observed are scored
    dev = {c: subset(part(c, "dev", 2), 60_000, 0) for c in C}; test = {c: part(c, "test", 1, True) for c in C}; info = dict(source=o.source, seed=o.seed)
    pooled = o.source == "POOLED"; rows, pats, X = [], [], {"var": [], "curve": [], "weights": [], "experts": [], "alpha": []}
    for held in (C if pooled else [None]):
        srcs = [c for c in C if c != held] if pooled else [o.source]
        tr = cat([subset(part(c, "train", 1), CAP // len(srcs), o.seed) for c in srcs])
        M = {n: make(n, tr, o.L, o.epochs, o.seed) for n in (["nbeats"] if pooled else o.learners.split(","))}; oth = [n for n in M if n != "nbeats"]
        if pooled: prior = fu.blend_equal([(*cc.experts(M["nbeats"], dev[c]), dev[c]["y"]) for c in srcs])
        else:
            E = {c: cc.experts(M["nbeats"], dev[c]) for c in C}; P = lambda c: (dev[c]["feat"], *E[c], dev[c]["y"]); z = dev[o.source]
            prior = cc.fixed_blend(*E[o.source], z["y"]); g_src = cc.train_gate([P(o.source)], o.gate_epochs, o.seed); g_all = cc.train_gate([P(c) for c in C], o.gate_epochs, o.seed)
            priors = {n: cc.fixed_blend(*cc.experts(M[n], z), z["y"]) for n in oth}
        for t in ([held] if pooled else C):
            d = test[t]; sc = ~np.isnan(d["y"]).any(1); pid, y = d["pid"][sc], d["y"][sc]; pers, nb = cc.experts(M["nbeats"], d); on = cc.online_alpha(d, pers, nb, prior)
            mix = lambda a: a * pers + (1 - a) * nb
            if pooled: al, F = {}, {"nbeats_pooled": nb, "pooled_blend": mix(prior), "pooled_online": mix(on)}
            else:
                g = cc.train_gate([P(c) for c in C if c != t], o.gate_epochs, o.seed); f = d["feat"]
                al = {"fixed_blend": np.broadcast_to(prior, nb.shape), "gate_source_only": g_src(f), "gate_target_unseen": g(f), "gate_target_informed": g_all(f), "online_router": on}
                Eo = {n: cc.experts(M[n], d)[1] for n in oth}; F = {"persistence": pers, "nbeats": nb, **Eo, **{k: mix(v) for k, v in al.items()}}
                X["experts"].append(fu.other_experts(d, sc, pers, Eo, priors).assign(target=t, **info))
            F, al = ({k: v[sc] for k, v in q.items()} for q in (F, al))
            v, c = fu.variants(d, sc, pers, nb, prior, on); X["var"].append(v.assign(target=t, **info)); X["curve"].append(c.assign(target=t, **info))
            for h, mins in enumerate(cc.HORIZONS):
                X["weights"].append(dict(target=t, horizon=mins, prior=prior[h], alpha=on[sc][:, h].mean(), n_train=len(tr["y"]), origins=len(sc), scored=int(sc.sum()), **info))
                if al: X["alpha"].append(pd.DataFrame({"pid": pid, **{k: a[:, h] for k, a in al.items()}}).groupby("pid").mean().reset_index().assign(target=t, horizon=mins, **info))
                for k, f in F.items():
                    rows.append(dict(**info, target=t, horizon=mins, method=k, alpha=float(al[k][:, h].mean()) if k in al else np.nan, n=len(y), patients=len(set(pid)), low=int((y[:, h] < 70).sum()), **cc.score(y[:, h], f[:, h], pid)))
                q = fu.by_pid(pid, F, y, h).assign(glucose=y[:, h]); m = q.groupby("pid").mean(); m["sd"] = q.groupby("pid").glucose.std()
                pats.append(m.reset_index().assign(target=t, horizon=mins, **info))
    tag = f"{o.source}_s{o.seed}"; (out / "followup").mkdir(exist_ok=True)
    for n, x in X.items():
        if x: (pd.DataFrame(x) if n == "weights" else pd.concat(x)).to_csv(out / "followup" / f"{n}_{tag}.csv", index=False)
    pd.DataFrame(rows).to_csv(out / f"metrics_{tag}.csv", index=False); pd.concat(pats).to_csv(out / f"patients_{tag}.csv", index=False)
    print(tag, "done", {n: sum(p.numel() for p in m.parameters()) for n, m in M.items()}, flush=True)


if __name__ == "__main__": main()
