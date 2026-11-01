"""Single-core inference-time benchmark (N = 2000, 40 windows of the main set, OMP/BLAS threads = 1).
KAPPA = evidence extraction + 12 trees ensembles (4 heads x 3) + projection; classical estimators at one setting each."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
import numpy as np, json, time, warnings
warnings.filterwarnings('ignore')
import nolds, skdim
from evidence import evidence, compact_columns, choose_tau
from kappa_model import fit_predict, project
from protocol import ROOT, load_library, targets

Z = np.load(os.path.join(ROOT, 'data', 'windows_main.npz'), allow_pickle=True)
LIB = load_library(); COLS, _ = compact_columns()
idx = np.where(Z['N'] == 2000)[0][::97][:40]
X = [Z['raw'][i, :2000].astype(float) for i in idx]
F = np.nan_to_num(Z['F'][:, COLS].astype(np.float32)); Y = targets(Z['name'], Z['ppp'], LIB)
_, models = fit_predict(F[:3000], Y[:3000], F[:2])
res = {}


def bench(name, fn):
    fn(X[0])
    t = time.perf_counter()
    for x in X:
        fn(x)
    res[name] = 1e3 * (time.perf_counter() - t) / len(X)
    print(name, round(res[name], 1), 'ms', flush=True)


def kappa(x):
    f, _ = evidence(x)
    f = np.nan_to_num(f[COLS])[None, :]
    P = np.array([[m.predict(f)[0] for m in models]])
    return project(P, np.ones_like(P))


def embed(s, m, tau):
    L = len(s) - (m - 1) * tau
    return np.stack([s[k * tau:k * tau + L] for k in range(m)], 1)


bench('KAPPA (all four invariants)', kappa)
bench('GP (nolds)', lambda x: nolds.corr_dim(x, emb_dim=6, lag=choose_tau(x)))
bench('Rosenstein (nolds)', lambda x: nolds.lyap_r(x, emb_dim=6, lag=choose_tau(x), min_tsep=2 * choose_tau(x), trajectory_len=20, fit='poly'))
bench('Eckmann (nolds)', lambda x: nolds.lyap_e(x, emb_dim=7, matrix_dim=3, min_tsep=2 * choose_tau(x), tau=1))
bench('TwoNN', lambda x: skdim.id.TwoNN().fit(embed(x, 6, choose_tau(x))[::2]).dimension_)
bench('Levina–Bickel MLE', lambda x: skdim.id.MLE(K=20).fit(embed(x, 6, choose_tau(x))[::2]).dimension_)
bench('CorrInt', lambda x: skdim.id.CorrInt().fit(embed(x, 6, choose_tau(x))[::2]).dimension_)
try:
    from aeon.transformations.collection.convolution_based import MiniRocket
    mr = MiniRocket(n_kernels=10000, random_state=0, n_jobs=1).fit(np.stack(X)[:, None, :].astype(np.float32))
    bench('MiniRocket', lambda x: mr.transform(x[None, None, :].astype(np.float32)))
except Exception as e:
    print('minirocket skipped', e)
json.dump(res, open(os.path.join(ROOT, 'results', 'runtime_bench.json'), 'w'), indent=1)
