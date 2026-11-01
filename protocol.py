"""Shared evaluation protocol: targets, system-level folds, metrics."""
import numpy as np, json, os
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.abspath(__file__))


def load_library():
    return json.load(open(os.path.join(ROOT, 'results', 'library.json')))


def targets(names, ppp, lib=None):
    """Y (n, 4) = D2, D_KY, log(lambda1 per sample), log(h per sample); sampling at ppp points/period."""
    lib = lib or load_library()
    S = dict(lib['systems']); S.update(lib.get('external', {}))
    Y = np.zeros((len(names), 4))
    for i, (n, p) in enumerate(zip(names, ppp)):
        s = S[n]
        dt = s['period'] / p
        Y[i] = [s['d2'], s['dky'], np.log(s['lam1'] * dt), np.log(s['h'] * dt)]
    return Y


def stratified_system_folds(lib, n_splits=5, seed=0):
    """Sort systems by D_KY, split the sorted list into blocks of n_splits and assign folds at random
    inside each block (stratified grouped K-fold). Returns dict system -> fold."""
    rng = np.random.default_rng(seed)
    names = sorted(lib['systems'], key=lambda n: (lib['systems'][n]['dky'], n))
    fold = {}
    for b in range(0, len(names), n_splits):
        blk = names[b:b + n_splits]
        perm = rng.permutation(n_splits)[:len(blk)]
        for n, f in zip(blk, perm):
            fold[n] = int(f)
    return fold


def cluster_folds(lib, n_splits=5, seed=0):
    """Leave-cluster-out: whole clusters (similar systems / parametric families) share a fold."""
    rng = np.random.default_rng(seed)
    cl = {n: s['cluster'] for n, s in lib['systems'].items()}
    ids = sorted(set(cl.values()))
    sizes = {c: sum(1 for v in cl.values() if v == c) for c in ids}
    order = sorted(ids, key=lambda c: (-sizes[c], rng.random()))
    load = np.zeros(n_splits); cf = {}
    for c in order:
        f = int(np.argmin(load + 1e-3 * rng.random(n_splits)))
        cf[c] = f; load[f] += sizes[c]
    return {n: cf[c] for n, c in cl.items()}


def metrics(yhat, y, rel_tol=0.10):
    e = np.abs(yhat - y)
    ok = np.isfinite(yhat) & np.isfinite(y)
    return dict(mae=float(np.mean(e[ok])), medae=float(np.median(e[ok])), bias=float(np.mean((yhat - y)[ok])),
                within=float(np.mean(e[ok] / np.abs(y[ok]) < rel_tol)), spearman=float(spearmanr(yhat[ok], y[ok]).correlation),
                valid=float(ok.mean()), n=int(ok.sum()))


def system_mae(yhat, y, names):
    out = {}
    for n in np.unique(names):
        m = (names == n) & np.isfinite(yhat) & np.isfinite(y)
        if m.any():
            out[n] = float(np.mean(np.abs(yhat[m] - y[m])))
    return out


def paired_system_test(err_a, err_b, n_boot=4000, seed=0):
    """err_*: dict system -> MAE. Returns mean difference (a - b), bootstrap 95% CI over systems,
    Wilcoxon p-value and the fraction of systems where a < b."""
    from scipy.stats import wilcoxon
    ks = sorted(set(err_a) & set(err_b))
    a = np.array([err_a[k] for k in ks]); b = np.array([err_b[k] for k in ks])
    d = a - b
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    try:
        p = float(wilcoxon(a, b).pvalue)
    except Exception:
        p = float('nan')
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=p,
                win=float(np.mean(a < b)), n=len(ks))
