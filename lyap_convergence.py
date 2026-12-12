"""Convergence of the reference Lyapunov spectra with the integration step, the averaging time and the
orthonormalization interval, for systems whose second exponent is closest to zero.

For each system the Benettin/QR spectrum is computed with
  * three integration steps (half, equal to and twice the number of steps per period of the reference),
  * orthonormalization after every 1, 5 and 10 steps (reference step),
  * running averages after 100, 200, 400 and 800 dominant periods,
and once more with the flow direction removed: the perturbations are kept orthogonal to the vector field,
so that the n - 1 remaining exponents are obtained without the exponent of the flow direction.
Output: results/lyap_convergence.json
"""
import numpy as np, os, sys, json, time, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
from lyap_ref import make_batched_rhs, rk4

ROOT = os.path.dirname(os.path.abspath(__file__))
SYSTEMS = ['Lorenz', 'HyperCai', 'HyperPang', 'HyperXu', 'HyperRossler', 'HyperLorenz',
           'L96_N8_F6', 'LorenzChain_N3_e0.5', 'RosslerRing_N3_e0.02']
CHECK = (100, 200, 400, 800)


def system(name):
    Z = np.load(os.path.join(ROOT, 'data', 'traj60', name + '.npz'))
    x0 = Z['X'][0][-1].astype(float); period = float(Z['period'])
    if name.startswith(('L96_', 'RosslerRing', 'LorenzChain')):
        from extra_systems import FAMILIES
        f, _ = FAMILIES[name][1]()
        dt = period / 60.0; sub = int(np.ceil(dt / 0.01)); spp = 60 * sub
    else:
        import dysts.flows as F
        from lyap_ref import META
        m = getattr(F, name)()
        f, _ = make_batched_rhs(m)
        sp = META[name].get('lyapunov_spectrum_estimated') or [1.0]
        spp = int(max(200, np.ceil(abs(min(sp)) * float(m.period))))    # same rule as the reference spectra
    return f, x0, period, spp


def benettin_runs(f, x0, period, spp, qr_every=1, transverse=False, n_tr_periods=20):
    d = len(x0); h = period / spp
    x = np.array(x0, float); t = 0.0
    for _ in range(n_tr_periods * spp):
        x = rk4(f, x[:, None], t, h)[:, 0]; t += h
    k = d - 1 if transverse else d
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0][:, :k]
    if transverse:
        fv = f(x[:, None], t)[:, 0]; fv /= np.linalg.norm(fv)
        Q = Q - fv[:, None] * (fv @ Q)[None, :]; Q = np.linalg.qr(Q)[0]
    logs = np.zeros(k); out = {}
    n_total = max(CHECK) * spp
    for i in range(1, n_total + 1):
        eps = 1e-8 * (1.0 + np.linalg.norm(x))
        Y = rk4(f, np.concatenate([x[:, None], x[:, None] + eps * Q], 1), t, h); t += h
        x = Y[:, 0]; V = (Y[:, 1:] - x[:, None]) / eps
        if i % qr_every == 0 or i == n_total:
            if transverse:
                fv = f(x[:, None], t)[:, 0]; fv /= np.linalg.norm(fv)
                Qf, R = np.linalg.qr(np.concatenate([fv[:, None], V], 1))
                dg = np.diag(R)[1:]; Qn = Qf[:, 1:]
            else:
                Qn, R = np.linalg.qr(V); dg = np.diag(R)
            logs += np.log(np.abs(dg) + 1e-300)
            sg = np.sign(dg); sg[sg == 0] = 1; Q = Qn * sg[None, :]
        else:
            Q = V
        if i % spp == 0 and (i // spp) in CHECK:
            out[i // spp] = np.sort(logs / (i * h))[::-1].tolist()
        if not np.all(np.isfinite(x)):
            return None
    return out


def job(args):
    name, kind, val = args
    f, x0, period, spp = system(name)
    t0 = time.time()
    if kind == 'step':
        r = benettin_runs(f, x0, period, int(round(spp * val)))
    elif kind == 'qr':
        r = benettin_runs(f, x0, period, spp, qr_every=int(val))
    else:
        r = benettin_runs(f, x0, period, spp, transverse=True)
    return name, kind, val, dict(spectra=r, spp=int(round(spp * val)) if kind == 'step' else spp, period=period, secs=time.time() - t0)


if __name__ == '__main__':
    names = sys.argv[1:] or SYSTEMS
    jobs = [(n, 'step', v) for n in names for v in (0.5, 1.0, 2.0)] + [(n, 'qr', v) for n in names for v in (5, 10)] + \
           [(n, 'transverse', 1) for n in names]
    jobs.sort(key=lambda j: (j[1] != 'step' or j[2] != 2.0))          # longest runs first
    fn = os.path.join(ROOT, 'results', 'lyap_convergence.json')
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    jobs = [j for j in jobs if f'{j[0]}|{j[1]}|{j[2]}' not in res]
    t0 = time.time()
    with Pool(os.cpu_count()) as p:
        for name, kind, val, r in p.imap_unordered(job, jobs):
            res[f'{name}|{kind}|{val}'] = r
            last = r['spectra'][max(CHECK)] if r['spectra'] else None
            print(name, kind, val, None if last is None else np.round(last[:4], 4), round(r['secs']), round(time.time() - t0), flush=True)
            json.dump(res, open(fn, 'w'))
