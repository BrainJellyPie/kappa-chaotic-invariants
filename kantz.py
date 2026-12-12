"""Kantz divergence curves for every record of a set (Kantz 1994).

For embedding dimensions m in {3, 5, 7} (delay from the 1/e autocorrelation time, Theiler window max(2 tau, 10)),
up to 400 reference vectors and neighbourhood radii eps in {0.1, 0.2, 0.4} (distances divided by sqrt(m), as in
the evidence), S(k) = < ln < |s_{i+k} - s_{j+k}| >_{j in U_eps(i)} >_i for k = 0..40. The slope of S over a
range of k estimates lambda1 per sample; tuned variants select (m, eps, range) on training systems.
Usage: python kantz.py <set>  -> data/kantz_<set>.npz with curves of shape (n, 3, 3, 41)
"""
import numpy as np, os, sys, time
from multiprocessing import Pool
from evidence import choose_tau

ROOT = os.path.dirname(os.path.abspath(__file__))
MS = (3, 5, 7)
EPS = (0.1, 0.2, 0.4)
K = 40
NREF = 400


def curves(x, seed=0):
    s = (x - x.mean()) / x.std()
    tau = choose_tau(s); W = max(2 * tau, 10)
    rng = np.random.default_rng(seed)
    out = np.full((len(MS), len(EPS), K + 1), np.nan)
    for a, m in enumerate(MS):
        L = len(s) - (m - 1) * tau - K
        if L < 50:
            continue
        E = np.stack([s[j * tau:j * tau + L] for j in range(m)], 1)
        ref = np.sort(rng.choice(L, min(NREF, L), replace=False))
        D = np.sqrt(((E[ref][:, None, :] - E[None, :, :]) ** 2).sum(-1) / m)
        D[np.abs(ref[:, None] - np.arange(L)[None, :]) <= W] = np.inf
        last = (m - 1) * tau
        for b, eps in enumerate(EPS):
            ii, jj = np.where(D < eps)
            if len(ii) == 0:
                continue
            k = np.arange(K + 1)
            diff = np.abs(s[ref[ii][:, None] + last + k[None, :]] - s[jj[:, None] + last + k[None, :]])
            cnt = np.bincount(ii, minlength=len(ref)).astype(float)
            ok = cnt > 0
            S = np.zeros((len(ref), K + 1))
            for kk in range(K + 1):
                S[:, kk] = np.bincount(ii, weights=diff[:, kk], minlength=len(ref))
            S = S[ok] / cnt[ok][:, None]
            out[a, b] = np.mean(np.log(S + 1e-12), 0)
    return out


def run(args):
    i, x = args
    return i, curves(np.asarray(x, float), seed=i % 1000)


if __name__ == '__main__':
    setname = sys.argv[1]
    Z = np.load(os.path.join(ROOT, 'data', f'windows_{setname}.npz'), allow_pickle=True)
    raw, N = Z['raw'], Z['N']
    jobs = [(i, raw[i, :N[i]]) for i in range(len(N))]
    t0 = time.time(); res = {}
    with Pool(os.cpu_count()) as p:
        for k, (i, c) in enumerate(p.imap_unordered(run, jobs, chunksize=8)):
            res[i] = c
            if k % 1000 == 0:
                print(setname, k, round(time.time() - t0), flush=True)
    np.savez_compressed(os.path.join(ROOT, 'data', f'kantz_{setname}.npz'), S=np.array([res[i] for i in range(len(N))], np.float32))
    print('done', setname, round(time.time() - t0), flush=True)
