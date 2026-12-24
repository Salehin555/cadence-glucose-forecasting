"""Exploratory analyses (i) to (l) of the change log in EVALUATION_PLAN.md, one (source, seed) cell at a time.
  python extra.py --data CSV --late CSV_LATE --out RESULTS --source Shanghai --seed 0 --threads 4      (or --source POOLED)
Trains the N-BEATS models and gates of run_study.py again with the same seeds, then adds simple weights without feedback, the router
on top of the adaptive linear model, the later window of pregnancy (target GLAM-late) and detection counts at clinical limits."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
import cadence_causal as cc, followup as fu, adaptive as ad
from run_study import CAP, cat, make, subset

LIMITS = [("low", 63), ("low", 70), ("high", 140), ("high", 180)]; SDS = np.arange(0, 101, 2.5)      # limits in mg/dL
COUNT = ["persistence", "nbeats", "fixed_blend", "gate_target_unseen", "online_router", "gate_target_informed", "adaptive_ar", "adaptive_online", "nbeats_pooled", "pooled_online"]


def sd_limit(parts):
    """Limit on the SD so far, one per lead time: persistence below it, N-BEATS otherwise. parts: (feat, pers, nb, y), cohorts weighted equally."""
    L = np.mean([[[np.abs(y[:, h] - np.where(f[:, 1] * 50 < s, p[:, h], n[:, h])).mean() for s in SDS] for h in range(3)] for f, p, n, y in parts], 0); return SDS[L.argmin(1)]


def counts(y, f, now):
    """Detection of readings beyond each limit. 'new' counts only origins at which the current reading is not beyond it."""
    out = []
    for side, c in LIMITS:
        b = (lambda v: v < c) if side == "low" else (lambda v: v > c); o, a, n = b(y), b(f), ~b(now)
        out.append(dict(side=side, limit=c, tp=int((o & a).sum()), fn=int((o & ~a).sum()), fp=int((~o & a).sum()), tp_new=int((o & a & n).sum()), fn_new=int((o & ~a & n).sum()), fp_new=int((~o & a & n).sum()), origins=len(y), origins_new=int(n.sum())))
    return out


def main():
    a = argparse.ArgumentParser()
    for k in ("data", "late", "out", "source"): a.add_argument("--" + k, required=True)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--threads", type=int, default=4); o = a.parse_args(); torch.set_num_threads(o.threads)
    G = cc.load(o.data); C = list(G); pick = lambda c, s: {p: g for p, g in G[c].items() if cc.split_of(c, p) == s}; info = dict(source=o.source, seed=o.seed)
    part = lambda c, s, stride, every=False: cc.build({c: pick(c, s)}, 16, cc.DAY, stride, every)[c, s]
    dev = {c: subset(part(c, "dev", 2), 60_000, 0) for c in C}; test = {c: part(c, "test", 1, True) for c in C}; test["GLAM-late"] = cc.build({"GLAM": cc.load(o.late)["GLAM"]}, 16, cc.DAY, 1, True)["GLAM", "test"]
    pooled = o.source == "POOLED"; pats, det, rules = [], [], []
    for held in (C if pooled else [None]):
        srcs = [c for c in C if c != held] if pooled else [o.source]; tr = cat([subset(part(c, "train", 1), CAP // len(srcs), o.seed) for c in srcs]); m = make("nbeats", tr, 16, 10, o.seed)
        if pooled: prior = fu.blend_equal([(*cc.experts(m, dev[c]), dev[c]["y"]) for c in srcs])
        else:
            E = {c: cc.experts(m, dev[c]) for c in C}; P = lambda c: (dev[c]["feat"], *E[c], dev[c]["y"]); prior = cc.fixed_blend(*E[o.source], dev[o.source]["y"])
            g_src, g_all = cc.train_gate([P(o.source)], 10, o.seed), cc.train_gate([P(c) for c in C], 10, o.seed); sd_src = sd_limit([P(o.source)])
            # adaptive linear model with the settings chosen by adaptive.py, and its own fixed blend from source development participants
            q = pd.read_csv(Path(o.out) / "followup" / f"adaptsettings_{o.source}.csv"); q = q[q.seed == o.seed]; k, hl = q.loc[q.dev_mae.idxmin(), ["k", "halflife"]]
            w0 = make("linear_ar", tr, 16, 0, o.seed).w.double().numpy(); Z = ad.design(tr["ctx"].astype(np.float64)); S = Z.T @ Z / len(Z) + 1e-8 * np.eye(Z.shape[1]); fa = lambda d: ad.roll(d["ctx"], ad.coefficients(d, w0, S, k, hl))
            z = part(o.source, "dev", 1, True); ok = ~np.isnan(z["y"]).any(1); p_ad = cc.fixed_blend(np.repeat(z["ctx"][:, -1:], 3, 1)[ok], fa(z)[ok], z["y"][ok])
        for t in ([held] + (["GLAM-late"] if held == "GLAM" else []) if pooled else test):
            d = test[t]; home = "GLAM" if t == "GLAM-late" else t; sc = ~np.isnan(d["y"]).any(1); pid, y = d["pid"][sc], d["y"][sc]; pers, nb = cc.experts(m, d); on = cc.online_alpha(d, pers, nb, prior); mix = lambda w, e=nb: w * pers + (1 - w) * e
            if pooled: F = {"persistence": pers, "nbeats_pooled": nb, "pooled_blend": mix(prior), "pooled_online": mix(on)}
            else:
                f = d["feat"]; rest = [P(c) for c in C if c != home]; g = cc.train_gate(rest, 10, o.seed); b_un = fu.blend_equal([r[1:] for r in rest]); sd_un = sd_limit(rest); x = fa(d)
                F = {"persistence": pers, "nbeats": nb, "fixed_blend": mix(prior), "gate_source_only": mix(g_src(f)), "gate_target_unseen": mix(g(f)), "online_router": mix(on), "gate_target_informed": mix(g_all(f)), "half": mix(.5), "blend_unseen": mix(b_un),
                     "sd_source": np.where(f[:, 1:2] * 50 < sd_src, pers, nb), "sd_unseen": np.where(f[:, 1:2] * 50 < sd_un, pers, nb), "adaptive_ar": x, "adaptive_blend": mix(p_ad, x), "adaptive_online": mix(cc.online_alpha(d, pers, x, p_ad), x)}
                rules += [dict(target=t, horizon=h, prior=prior[i], half=.5, blend_unseen=b_un[i], sd_source=sd_src[i], sd_unseen=sd_un[i], adaptive_prior=p_ad[i], k=k, halflife=hl, **info) for i, h in enumerate(cc.HORIZONS)]
            F = {n: v[sc] for n, v in F.items()}; now = pers[sc][:, 0]
            for i, h in enumerate(cc.HORIZONS):
                pats.append(fu.by_pid(pid, F, y, i).groupby("pid").mean().reset_index().assign(target=t, horizon=h, n=len(y), **info)); det += [dict(target=t, horizon=h, method=n, **r, **info) for n in F if n in COUNT for r in counts(y[:, i], F[n][:, i], now)]
    out = Path(o.out) / "extra"; out.mkdir(exist_ok=True); tag = f"{o.source}_s{o.seed}"
    for n, v in (("patients", pd.concat(pats)), ("detection", pd.DataFrame(det)), ("rules", pd.DataFrame(rules))):
        if len(v): v.to_csv(out / f"{n}_{tag}.csv", index=False)
    print(tag, "done", flush=True)


if __name__ == "__main__": main()
