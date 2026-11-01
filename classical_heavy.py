"""Classical estimators from external reference implementations, run on raw windows.

  nolds.corr_dim  (Grassberger-Procaccia, RANSAC fit)           m in {4, 6, 8}
  nolds.lyap_r    (Rosenstein)                                   m in {4, 6, 8}
  nolds.lyap_e    (Eckmann et al. spectrum -> lambda1, h, D_KY)  (emb, matrix) in {(7,3), (10,4), (13,5)}
  skdim TwoNN, MLE (Levina-Bickel, k=20), CorrInt on delay embeddings, m in {4, 6, 8}
Subset: the first observable of trajectories 1-2 of every system in the main set, all lengths and noise levels.
Hyper-parameters are later selected on training systems only (tune_select in classical.py).
Usage: python classical_heavy.py <set>  -> results/heavy_<set>.npz
"""
import numpy as np, os, sys, time, warnings, signal
from multiprocessing import Pool
warnings.filterwarnings('ignore')
import nolds, skdim
from evidence import choose_tau
from lyap_ref import ky_dim

ROOT = os.path.dirname(os.path.abspath(__file__))
MS = (4, 6, 8)
EK = ((7, 3), (10, 4), (13, 5))


def embed(s, m, tau):
    L = len(s) - (m - 1) * tau
    return np.stack([s[k * tau:k * tau + L] for k in range(m)], 1)


def _alarm(sig, frm):
    raise TimeoutError()


def safe(fn, default=np.nan, secs=30):
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(secs)
    try:
        v = fn()
    except Exception:
        v = default
    signal.alarm(0)
    return v


def run(args):
    i, x = args
    x = np.asarray(x, float)
    tau = choose_tau(x)
    out = {}
    t0 = time.time()
    for m in MS:
        out[f'gp_m{m}'] = safe(lambda: nolds.corr_dim(x, emb_dim=m, lag=tau))
    out['t_gp'] = time.time() - t0; t0 = time.time()
    for m in MS:
        out[f'ros_m{m}'] = safe(lambda: nolds.lyap_r(x, emb_dim=m, lag=tau, min_tsep=2 * tau, trajectory_len=20, fit='poly'))
    out['t_ros'] = time.time() - t0; t0 = time.time()
    for (e, md) in EK:
        sp = safe(lambda: np.asarray(nolds.lyap_e(x, emb_dim=e, matrix_dim=md, min_tsep=2 * tau, tau=1)), default=None)
        if sp is None or not np.all(np.isfinite(sp)):
            out[f'eck_l1_{e}'] = out[f'eck_h_{e}'] = out[f'eck_ky_{e}'] = np.nan
        else:
            out[f'eck_l1_{e}'] = float(np.max(sp)); out[f'eck_h_{e}'] = float(np.clip(sp, 0, None).sum()); out[f'eck_ky_{e}'] = ky_dim(sp)
    out['t_eck'] = time.time() - t0; t0 = time.time()
    for m in MS:
        V = embed(x, m, tau)[::2]
        out[f'twonn_m{m}'] = safe(lambda: skdim.id.TwoNN().fit(V).dimension_)
        out[f'mle_m{m}'] = safe(lambda: skdim.id.MLE(K=20).fit(V).dimension_)
        out[f'corrint_m{m}'] = safe(lambda: skdim.id.CorrInt().fit(V).dimension_)
    out['t_skdim'] = time.time() - t0
    return i, out


if __name__ == '__main__':
    setname = sys.argv[1]
    Z = np.load(os.path.join(ROOT, 'data', f'windows_{setname}.npz'), allow_pickle=True)
    names, traj, obs, N, raw = Z['name'], Z['traj'], Z['obs'], Z['N'], Z['raw']
    if setname == 'main':
        first = {}
        for n, o in zip(names, obs):
            first.setdefault(n, o)
        idx = np.where(np.array([o == first[n] for n, o in zip(names, obs)]) & (traj <= 1))[0]
    else:
        idx = np.arange(len(names))
    print(setname, len(idx), 'windows', flush=True)
    jobs = [(int(i), raw[i, :N[i]]) for i in idx]
    res = {}
    t0 = time.time()
    with Pool(os.cpu_count()) as p:
        for k, (i, o) in enumerate(p.imap_unordered(run, jobs, chunksize=2)):
            res[i] = o
            if k % 100 == 0:
                print(k, round(time.time() - t0), flush=True)
    keys = sorted(res[idx[0]])
    np.savez(os.path.join(ROOT, 'results', f'heavy_{setname}.npz'), idx=idx,
             **{k: np.array([res[i][k] for i in idx], float) for k in keys})
    print('done', round(time.time() - t0))
