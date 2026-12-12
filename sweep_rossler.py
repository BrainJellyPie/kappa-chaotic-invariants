"""Two diffusively coupled Roessler oscillators (frequencies 0.97 and 1.03) over a range of coupling strengths.

Without coupling the pair has two positive exponents; strong coupling locks the oscillators and leaves one.
For each coupling strength eps the script stores three trajectories (60 points per dominant period, as for the
library) in data/traj60_sweep/ and the Benettin/QR spectrum over 400 periods in results/ref_lyap_sweep.json.
  python sweep_rossler.py scan    -> coarse spectra only (100 periods), results/sweep_scan.json
  python sweep_rossler.py build   -> trajectories and spectra on the final grid
"""
import numpy as np, os, sys, json, time
from multiprocessing import Pool
from extra_systems import rossler_ring, run_samples, rk4, dominant_period
from lyap_ref import ky_dim

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'data', 'traj60_sweep')
GRID = np.round(np.arange(0.01, 0.301, 0.01), 3)


def spectrum(f, x, h, n_steps):
    d = len(x); Q = np.eye(d); logs = np.zeros(d); half = None
    for i in range(n_steps):
        eps = 1e-8 * (1 + np.linalg.norm(x))
        Y = rk4(f, np.concatenate([x[:, None], x[:, None] + eps * Q], 1), 0.0, h)
        x = Y[:, 0]; V = (Y[:, 1:] - x[:, None]) / eps
        Q, R = np.linalg.qr(V); dg = np.diag(R)
        logs += np.log(np.abs(dg)); sg = np.sign(dg); sg[sg == 0] = 1; Q = Q * sg
        if i == n_steps // 2:
            half = logs.copy()
    T = n_steps * h
    return np.sort(logs / T)[::-1], np.sort(half / (T / 2))[::-1], np.sort((logs - half) / (T / 2))[::-1]


def scan(eps):
    f, x0 = rossler_ring(2, eps)
    period, x = dominant_period(f, x0)
    dt = period / 60.0; sub = int(np.ceil(dt / 0.01)); h = dt / sub
    lam, l1, l2 = spectrum(f, x, h, int(100 * 60 * sub))
    return dict(eps=float(eps), lam=lam.tolist(), period=period)


def build(eps):
    name = f'RosslerPair_e{eps:.3f}'
    f, x0 = rossler_ring(2, eps)
    t0 = time.time()
    period, x = dominant_period(f, x0)
    dt = period / 60.0; sub = int(np.ceil(dt / 0.01)); h = dt / sub
    rng = np.random.default_rng(0)
    xs, x = run_samples(f, x, h, sub, 1200)
    trajs = []
    for k in range(3):
        xk = x * (1 + 1e-3 * rng.normal(size=x.shape)) if k else x
        xs_k, _ = run_samples(f, xk, h, sub, 1200 + 30000)
        trajs.append(xs_k[1200:])
        x = xs_k[rng.integers(5000, 30000)]
    np.savez_compressed(os.path.join(OUT, name + '.npz'), X=np.stack(trajs).astype(np.float32), period=period, ppp=60)
    lam, l1, l2 = spectrum(f, trajs[0][-1].astype(float), h, int(400 * 60 * sub))
    return dict(name=name, eps=float(eps), lam=lam.tolist(), lam_half1=l1.tolist(), lam_half2=l2.tolist(), dky=ky_dim(lam),
                dky_h1=ky_dim(l1), dky_h2=ky_dim(l2), period=period, dt=h, spp=60 * sub, secs=time.time() - t0)


if __name__ == '__main__':
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == 'scan':
        grid = np.round(np.linspace(0.0, 0.3, 31), 3)
        res = []
        with Pool(os.cpu_count()) as p:
            for r in p.imap(scan, grid):
                res.append(r); print(r['eps'], np.round(r['lam'][:4], 4), flush=True)
        json.dump(res, open(os.path.join(ROOT, 'results', 'sweep_scan.json'), 'w'), indent=1)
    else:
        grid = [float(a) for a in sys.argv[2:]] or GRID
        fn = os.path.join(ROOT, 'results', 'ref_lyap_sweep.json')
        res = json.load(open(fn)) if os.path.exists(fn) else {}
        todo = [e for e in grid if f'RosslerPair_e{e:.3f}' not in res]
        with Pool(os.cpu_count()) as p:
            for r in p.imap_unordered(build, todo):
                res[r['name']] = r
                print(r['name'], np.round(r['lam'][:5], 4), round(r['dky'], 3), round(r['secs']), flush=True)
                json.dump(res, open(fn, 'w'), indent=1)
