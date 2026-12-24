"""Leakage checks.   python test_causality.py [CSV_FOLDER]
Without an argument the checks use synthetic series; with the folder of converted CSVs they also use real ones.
For many participants and cut points, everything after the cut is replaced (random values, random gaps, or nothing at all).
No forecast of any learner or router issued at or before the cut may change, and neither may the set of origins."""
import sys
import numpy as np, pandas as pd, torch
import adaptive as ad, cadence_causal as cc, followup as fu
from run_study import make

L, H = 16, max(cc.HORIZONS.values()); LEARNERS = ["nbeats", "nbeats_direct", "linear_ar", "dlinear", "lstm", "patchtst"]


def synth(n_pat, days, mean, sd, phi, seed):
    r = np.random.default_rng(seed); rows = []
    for p in range(n_pat):
        n = days * cc.DAY; z = np.zeros(n); e = r.normal(size=n)
        for i in range(2, n): z[i] = phi[0] * z[i - 1] + phi[1] * z[i - 2] + e[i]
        x = np.clip(mean + sd * z / z.std() + r.normal(0, 2, n), 40, 400); x[r.random(n) < .01] = np.nan
        rows.append(pd.DataFrame(dict(patient=f"p{p}", time=pd.date_range("2024-01-01", periods=n, freq="15min"), glucose=x)))
    return pd.concat(rows)


def forecasts(series, M, gate, prior):
    d = cc.windows(series, L, cc.DAY, 1, every=True); out = {}
    if d is None: return np.array([], int), out
    d["pid"] = np.full(len(d["t"]), "p", dtype=object)
    for n, m in M.items():
        p, f = cc.experts(m, d); a = cc.online_alpha(d, p, f, prior); out |= {n: f, n + "+online": a * p + (1 - a) * f}
        if n == "linear_ar": w0 = m.w.double().numpy(); out["adaptive_ar"] = np.concatenate([ad.roll(d["ctx"], ad.coefficients(d, w0, np.eye(len(w0)), 50, h)) for h in (4 * cc.DAY, np.inf)], 1)
        if n == "nbeats": g = gate(d["feat"]); l = fu.leader(d, p, f, prior); w = fu.inverse_error(d, p, f, prior); out |= {"inverse": w * p + (1 - w) * f, "persistence": p, "gate": g * p + (1 - g) * f, "leader": l * p + (1 - l) * f}
    return d["t"], out


def corrupt(x, cut, kind, r):
    if kind == "nothing after": return x[:cut + 1 + H] * np.where(np.arange(len(x[:cut + 1 + H])) > cut, np.nan, 1).astype(x.dtype)
    y = x.copy(); n = len(x) - cut - 1; v = r.uniform(40, 400, n).astype(x.dtype)
    if kind == "values and gaps": v[r.random(n) < .4] = np.nan
    y[cut + 1:] = v; return y


def check(G, M, gate, prior, cuts, seed, name):
    r = np.random.default_rng(seed); S = [s for g in G.values() for s in g.values() if len(s[1]) > 3 * cc.DAY]; worst, n, nm = 0, 0, 0
    for i in range(cuts):
        t_idx, x = S[r.integers(len(S))]; cut = int(r.integers(int(1.3 * cc.DAY), len(x) - 2 * H)); kind = ("values", "values and gaps", "nothing after")[i % 3]
        (ta, a), (tb, b) = forecasts((t_idx, x), M, gate, prior), forecasts((t_idx, corrupt(x, cut, kind, r)), M, gate, prior); ia, ib = ta <= cut, tb <= cut
        assert np.array_equal(ta[ia], tb[ib]), (name, kind, "the set of origins changed")
        for k in (a if ia.any() else ()):
            e = float(np.abs(a[k][ia] - b[k][ib]).max()); worst = max(worst, e); assert e < 1e-2, (name, kind, k, e)
        n += int(ia.sum()); nm = max(nm, len(a))
    print(f"{name}: {cuts} cuts, {n} origins, {nm} methods, largest change {worst:.1e} mg/dL")


def main(folder=None):
    torch.set_num_threads(4); G = {"smooth": cc.to_grid(synth(20, 5, 150, 45, (1.6, -.65), 1)), "flat": cc.to_grid(synth(20, 5, 98, 14, (.93, 0), 3))}
    D = cc.build(G, L, cc.DAY, 2); tr, dv = D["smooth", "train"], D["smooth", "dev"]; M = {n: make(n, tr, L, 2, 0) for n in LEARNERS}
    e = cc.experts(M["nbeats"], dv); prior = cc.fixed_blend(*e, dv["y"]); gate = cc.train_gate([(dv["feat"], *e, dv["y"])], 3, 0)
    check(G, M, gate, prior, 60, 9, "synthetic")
    if folder: check(cc.load(folder), M, gate, prior, 120, 10, "real series")
    # the check has teeth: features of the whole record do change
    x = next(iter(G["flat"].values()))[1]; y = corrupt(x, 300, "values", np.random.default_rng(0)); f = lambda v: cc.causal_features(v)[0][-1]
    assert np.abs(f(x) - f(y)).max() > .05; print("negative control: features of the full record change by", round(float(np.abs(f(x) - f(y)).max()), 2))
    # a later reading never changes an earlier grid point
    d = pd.DataFrame(dict(patient="p", time=pd.to_datetime(["2024-01-01 00:03", "2024-01-01 00:14", "2024-01-01 00:16", "2024-01-01 00:44"]), glucose=[100., 110., 150., 200.]))
    a, b = cc.to_grid(d)["p"][1], cc.to_grid(d.iloc[:2])["p"][1]; assert a[0] == b[0] == 110 and np.isfinite(a[1]) and a[2] == 200; print("grid: last reading of the preceding 15 minutes")
    # online weights equal a direct evaluation of the formula
    d = cc.windows(next(iter(G["smooth"].values())), L, cc.DAY, 1, every=True); d["pid"] = np.full(len(d["t"]), "p", dtype=object); p, q = cc.experts(M["nbeats"], d); A = cc.online_alpha(d, p, q, prior)
    for j in np.random.default_rng(1).integers(0, len(d["t"]), 40):
        for h, step in enumerate(cc.HORIZONS.values()):
            s = (d["t"] + step <= d["t"][j]) & np.isfinite(d["y"][:, h]); u, v = (p - q)[s, h].astype(float), (d["y"] - q)[s, h].astype(float); w = 2.0 ** (-(d["t"][j] - d["t"][s]) / (4 * cc.DAY))
            assert abs(np.clip(((w * u * v).sum() + 1250 * prior[h]) / ((w * u * u).sum() + 1250), 0, 1) - A[j, h]) < 1e-9
    print("online router: matches the published formula")
    # a recursion with two running sums per lead time gives the same weights, and past errors obey the bound of Section 3.5.2
    T, X = next(iter(G["smooth"].values())); pos = {int(t): i for i, t in enumerate(d["t"])}
    for h, step in enumerate(cc.HORIZONS.values()):
        a = b = 0.0; dec = 2.0 ** (-1 / (4 * cc.DAY)); a0 = prior[h]
        for t in range(int(d["t"][-1]) + 1):
            a *= dec; b *= dec; i = pos.get(t - step)
            if i is not None and np.isfinite(X[t]): u, v = float(p[i, h] - q[i, h]), float(X[t] - q[i, h]); w = dec ** step; a += w * u * v; b += w * u * u
            if t in pos: assert abs(min(1, max(0, (a + 1250 * a0) / (b + 1250))) - A[pos[t], h]) < 1e-9
        s = np.isfinite(d["y"][:, h]) & (d["t"] + step <= d["t"][-1]); w = dec ** (d["t"][-1] - d["t"][s]); e = lambda f: float((w * (d["y"][s, h] - f[s, h]).astype(float) ** 2).sum()); z = A[-1, h]
        assert e(z * p + (1 - z) * q) <= min(e(q) + 1250 * a0 ** 2, e(p) + 1250 * (1 - a0) ** 2) + 1e-6
    print("online router: two-number recursion gives the same weights; bound on past error holds")
    for c in G:
        s = [set(D[c, k]["pid"]) for k in ("train", "dev", "test") if (c, k) in D]; assert not any(s[i] & s[j] for i in range(len(s)) for j in range(i))
    print("splits: no participant in two sets\nALL CHECKS PASSED")


if __name__ == "__main__": main(*sys.argv[1:])
