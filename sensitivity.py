"""Sensitivity of KAPPA to the embedding choices of the evidence: largest embedding dimension, delay rule and
Theiler window. The evidence is recomputed for the main-set records of the first trajectory of every system
with N = 2000 and sigma in {0, 0.10} under
each variant (one choice changed at a time), and the heads are retrained and evaluated with the same five
leave-systems-out folds.  python sensitivity.py [variant ...]  -> results/sensitivity.json
"""
import numpy as np, os, sys, json, time, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
import evidence as EV
from protocol import ROOT, load_library, targets, stratified_system_folds
from kappa_model import fit_predict

LIB = load_library()


def ami_tau(s, bins=16, maxlag=None):
    """First local minimum of the average mutual information (histogram estimate)."""
    maxlag = maxlag or max(2, len(s) // 40)
    q = np.digitize(s, np.quantile(s, np.linspace(0, 1, bins + 1)[1:-1]))
    prev = None
    for lag in range(1, maxlag + 1):
        a, b = q[:-lag], q[lag:]
        J = np.histogram2d(a, b, bins=bins)[0]; J /= J.sum()
        pa, pb = J.sum(1), J.sum(0)
        nzm = J > 0
        mi = (J[nzm] * np.log(J[nzm] / (pa[:, None] * pb[None, :])[nzm])).sum()
        if prev is not None and mi > prev:
            return lag - 1
        prev = mi
    return maxlag


VARIANTS = {
    'reference': {},
    'largest embedding dimension 6': dict(M=(2, 3, 4, 5, 6)),
    'largest embedding dimension 10': dict(M=tuple(range(2, 11))),
    'largest embedding dimension 12': dict(M=tuple(range(2, 13))),
    'delay from mutual information': dict(tau='ami'),
    'delay doubled': dict(tau=2.0),
    'Theiler window of one period': dict(theiler='period'),
}


def configure(v):
    spec = VARIANTS[v]
    EV.M_LIST = spec.get('M', (2, 3, 4, 5, 6, 7, 8))
    EV.DIV_M = tuple(m for m in (3, 5, 7) if m in EV.M_LIST) or (3,)
    t = spec.get('tau')
    if t is None:
        EV.TAU_RULE = lambda s: EV.choose_tau(s)
    elif t == 'ami':
        EV.TAU_RULE = lambda s: int(np.clip(ami_tau(s), 1, max(1, len(s) // 40)))
    else:
        EV.TAU_RULE = lambda s, t=t: int(max(1, round(t * EV.choose_tau(s))))
    th = spec.get('theiler')
    EV.THEILER = (lambda tau: max(2 * tau, 10)) if th is None else ((lambda tau: tau) if th == 'tau' else (lambda tau: 30))


def job(args):
    v, i, x = args
    configure(v)
    f, _ = EV.evidence(x, seed=i % 1000)
    return i, f


if __name__ == '__main__':
    Z = np.load(os.path.join(ROOT, 'data', 'windows_main.npz'), allow_pickle=True)
    rows = np.where((Z['N'] == 2000) & np.isin(Z['noise'], (0.0, 0.10)) & (Z['traj'] == 0))[0]
    names, ppp = Z['name'][rows], Z['ppp'][rows]
    Y = targets(names, ppp, LIB)
    fold = stratified_system_folds(LIB, seed=0); fm = np.array([fold[n] for n in names])
    fn = os.path.join(ROOT, 'results', 'sensitivity.json')
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    for v in (sys.argv[1:] or list(VARIANTS)):
        if v in res:
            continue
        t0 = time.time()
        jobs = [(v, int(i), Z['raw'][i, :Z['N'][i]].astype(float)) for i in rows]
        with Pool(os.cpu_count()) as p:
            F = dict(p.imap_unordered(job, jobs, chunksize=8))
        F = np.nan_to_num(np.array([F[int(i)] for i in rows], np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        P = np.zeros_like(Y)
        for f in range(5):
            P[fm == f], _ = fit_predict(F[fm != f], Y[fm != f], F[fm == f], seed=0)
        res[v] = dict(mae=np.nanmean(np.abs(P - Y), 0).tolist(), n_features=int(F.shape[1]), secs=time.time() - t0)
        print(v, np.round(res[v]['mae'], 4), F.shape, round(time.time() - t0), flush=True)
        json.dump(res, open(fn, 'w'), indent=1)
