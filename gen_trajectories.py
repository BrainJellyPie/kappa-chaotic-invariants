"""Generate long clean trajectories for every dissipative, non-delay dysts flow.

Per system: 3 trajectories x 30,000 samples at 60 points per dominant period (500 periods each),
after a 20-period burn-in. Trajectory 1 starts from the dysts default initial condition; trajectories
2 and 3 start from perturbed points of trajectory 1 and decorrelate through the dynamics.
Saved as float32 npz in data/traj60/<name>.npz.
"""
import numpy as np, os, sys, json, time, warnings, zlib, signal
from multiprocessing import Pool
warnings.filterwarnings('ignore')
import dysts
import dysts.flows as F

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'data', 'traj60')
os.makedirs(OUT, exist_ok=True)
META = json.load(open(os.path.join(os.path.dirname(dysts.__file__), 'data', 'chaotic_attractors.json')))
PPP, NKEEP, NBURN = 60, 30000, 1200


def integrate(m, ic):
    X = m.make_trajectory(NKEEP + NBURN, pts_per_period=PPP, method='LSODA', rtol=1e-7, atol=1e-9, init_cond=ic)
    if X is None or X.ndim != 2 or X.shape[0] != NKEEP + NBURN or not np.isfinite(X).all():
        return None
    return X[NBURN:]


def run(name):
    fn = os.path.join(OUT, name + '.npz')
    if os.path.exists(fn):
        return name, 'cached'
    t0 = time.time()

    def _alarm(sig, frm):
        raise TimeoutError('timeout')
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(240)
    try:
        m = getattr(F, name)()
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        X1 = integrate(m, None)
        if X1 is None:
            return name, 'fail-1'
        trajs = [X1]
        for k in range(2):
            ic = X1[rng.integers(NKEEP // 4, NKEEP)].astype(float)
            ic = ic * (1 + 1e-3 * rng.normal(size=ic.shape))
            Xk = integrate(m, ic)
            if Xk is None:
                return name, f'fail-{k + 2}'
            trajs.append(Xk)
        np.savez_compressed(fn, X=np.stack(trajs).astype(np.float32), period=m.period, ppp=PPP)
        signal.alarm(0)
        return name, round(time.time() - t0, 1)
    except Exception as e:
        signal.alarm(0)
        return name, 'ERR ' + str(e)[:100]


if __name__ == '__main__':
    names = [k for k, v in META.items() if not v.get('delay') and not v.get('hamiltonian')]
    print(len(names), 'systems', flush=True)
    t0 = time.time()
    with Pool(os.cpu_count(), maxtasksperchild=1) as p:
        for r in p.imap_unordered(run, names):
            print(*r, round(time.time() - t0), flush=True)
    print('done', round(time.time() - t0))
