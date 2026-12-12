"""Dependence of the long-record correlation dimension on the number of points.

The reference protocol of d2_ref.py (full state, 30 points per period, z-scored coordinates, Theiler window of
one period, flattest 0.8-decade window) is applied to the first n/3 points of each of the three trajectories,
for n = 2,500, 5,000, 10,000, 20,000 and 45,000, with min(4000, n) reference points. The catalogue
estimator of the dysts package (corr_gpdim) is applied to the same point sets for comparison.
Output: results/d2_convergence.json
"""
import numpy as np, os, sys, json, time, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
from d2_ref import corr_hist, scaling_d2

ROOT = os.path.dirname(os.path.abspath(__file__))
SIZES = (2500, 5000, 10000, 20000, 45000)


def run(name):
    from dysts.analysis import gp_dim
    Z = np.load(os.path.join(ROOT, 'data', 'traj60', name + '.npz'))
    X0 = Z['X'][:, ::2, :].astype(np.float64)
    keep = X0.reshape(-1, X0.shape[-1]).std(0) > 1e-8
    X0 = X0[:, :, keep]
    X = (X0 - X0.reshape(-1, X0.shape[-1]).mean(0)) / X0.reshape(-1, X0.shape[-1]).std(0)
    out = dict(name=name, n=list(SIZES), d2=[], d2_dysts=[])
    t0 = time.time()
    rng = np.random.default_rng(1)
    for n in SIZES:
        k = n // 3
        C, tot = corr_hist(X[:, :k, :], min(4000, 3 * k), np.random.default_rng(0))
        out['d2'].append(float(scaling_d2(C, tot)[0]))
        # catalogue estimator: power law of the correlation sum between the 5th and 50th percentiles of all
        # pairwise distances of the raw state vectors (dysts.analysis.gp_dim), on at most 3000 points
        P = X0[:, :k, :].reshape(-1, X0.shape[-1])
        P = P[np.sort(rng.choice(len(P), min(3000, len(P)), replace=False))]
        try:
            out['d2_dysts'].append(float(gp_dim(P)))
        except Exception:
            out['d2_dysts'].append(float('nan'))
    out['secs'] = time.time() - t0
    return out


if __name__ == '__main__':
    lib = json.load(open(os.path.join(ROOT, 'results', 'library.json')))
    names = sys.argv[1:] or sorted(lib['systems'])
    fn = os.path.join(ROOT, 'results', 'd2_convergence.json')
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    todo = [n for n in names if n not in res]
    t0 = time.time()
    with Pool(os.cpu_count()) as p:
        for r in p.imap_unordered(run, todo):
            res[r['name']] = r
            print(r['name'], np.round(r['d2'], 3), np.round(r['d2_dysts'], 3), round(r['secs']), round(time.time() - t0), flush=True)
            json.dump(res, open(fn, 'w'))
