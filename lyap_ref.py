"""Reference Lyapunov spectra by the Benettin/QR method with a 4th-order Runge-Kutta flow map.

The tangent dynamics are obtained from d finite-perturbation clones of the reference orbit that are
integrated with the same RK4 step (discrete linearisation of the numerical flow map) and
re-orthonormalised by QR after every step. Clones are evaluated in one vectorised call to the
system's right-hand side when the dysts implementation allows it.
"""
import numpy as np, warnings, json, os, sys, time
warnings.filterwarnings('ignore')
import dysts, dysts.flows as F

META = json.load(open(os.path.join(os.path.dirname(dysts.__file__), 'data', 'chaotic_attractors.json')))


def make_batched_rhs(m):
    """Return f(X, t) for X of shape (d, B) -> (d, B)."""
    d = len(np.atleast_1d(m.ic))
    Xb = np.asarray(m.ic, float)[:, None] + 1e-3 * np.random.default_rng(0).normal(size=(d, 3))

    def f1(X, t):
        out = m._rhs(*X, t, *m.param_list)
        return np.array(np.broadcast_arrays(*[np.asarray(o, float) for o in out]))

    def f2(X, t):
        return np.asarray(m.rhs(X, t), float).reshape(X.shape)

    def f3(X, t):
        return np.stack([np.asarray(m.rhs(X[:, k], t), float) for k in range(X.shape[1])], 1)

    ref = f3(Xb, 0.0)
    for f in (f1, f2):
        try:
            out = f(Xb, 0.0)
            if out.shape == ref.shape and np.allclose(out, ref, rtol=1e-9, atol=1e-12):
                return f, f.__name__
        except Exception:
            pass
    return f3, 'f3'


def rk4(f, X, t, dt):
    k1 = f(X, t)
    k2 = f(X + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(X + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(X + dt * k3, t + dt)
    return X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def benettin(m, f, x0, dt, n_transient, n_steps, eps_rel=1e-8):
    d = len(x0)
    x = np.array(x0, float); t = 0.0
    for _ in range(n_transient):
        x = rk4(f, x[:, None], t, dt)[:, 0]; t += dt
        if not np.all(np.isfinite(x)):
            return None
    Q = np.eye(d)
    logs = np.zeros((n_steps, d))
    for i in range(n_steps):
        eps = eps_rel * (1.0 + np.linalg.norm(x))
        B = np.concatenate([x[:, None], x[:, None] + eps * Q], 1)
        Y = rk4(f, B, t, dt); t += dt
        x = Y[:, 0]
        V = (Y[:, 1:] - x[:, None]) / eps
        Q, R = np.linalg.qr(V)
        dg = np.diag(R)
        logs[i] = np.log(np.abs(dg) + 1e-300)
        sgn = np.sign(dg); sgn[sgn == 0] = 1
        Q = Q * sgn[None, :]
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(logs[i])):
            return None
    return logs


def ky_dim(lam):
    lam = np.sort(np.asarray(lam, float))[::-1]
    c = np.cumsum(lam)
    j = np.where(c >= 0)[0]
    if len(j) == 0:
        return 0.0
    j = j[-1]
    if j + 1 >= len(lam):
        return float(len(lam))
    return float(j + 1 + c[j] / abs(lam[j + 1]))


def spectrum(name, periods=300, spp0=200, max_steps=500_000):
    m = getattr(F, name)()
    f, kind = make_batched_rhs(m)
    period = float(m.period)
    sp = META[name].get('lyapunov_spectrum_estimated') or [1.0]
    stiff = abs(min(sp)) * period  # rough stiffness from catalogue, only used to set step size
    spp = int(max(spp0, np.ceil(stiff / 1.0)))
    out = None
    for attempt in range(4):
        dt = period / spp
        n_steps = int(min(periods * spp, max_steps))
        n_tr = int(min(20 * spp, max_steps // 10))
        t0 = time.time()
        logs = benettin(m, f, np.asarray(m.ic, float), dt, n_tr, n_steps)
        if logs is not None:
            T = n_steps * dt
            lam = logs.sum(0) / T
            h = n_steps // 2
            lam1 = logs[:h].sum(0) / (h * dt); lam2 = logs[h:].sum(0) / ((n_steps - h) * dt)
            out = dict(name=name, lam=np.sort(lam)[::-1].tolist(), lam_half1=np.sort(lam1)[::-1].tolist(),
                       lam_half2=np.sort(lam2)[::-1].tolist(), dky=ky_dim(lam), dky_h1=ky_dim(lam1), dky_h2=ky_dim(lam2),
                       period=period, dt=dt, spp=spp, n_periods=n_steps / spp, rhs_kind=kind, secs=time.time() - t0)
            break
        spp *= 2
    return out


if __name__ == '__main__':
    for n in sys.argv[1:]:
        r = spectrum(n, periods=int(os.environ.get('PERIODS', 300)))
        print(n, None if r is None else (np.round(r['lam'], 4), round(r['dky'], 4), r['rhs_kind'], round(r['secs'], 1), r['spp']))
