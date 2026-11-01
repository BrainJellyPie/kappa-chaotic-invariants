"""Higher-dimensional chaotic flows outside dysts, used to widen the dimension range of the library
(Lorenz-96 rings, diffusively coupled Rossler rings, diffusively coupled Lorenz chains), and the
Mackey-Glass delay equation used only as an out-of-library stress test.

Every right-hand side is vectorised over a batch of states, X of shape (d, B), so the same code serves
trajectory generation and the Benettin/QR clones. Integration: classical RK4 with 10 sub-steps per
stored sample (60 samples per dominant period); dominant period from the power spectrum of an initial run.
"""
import numpy as np, os, json, sys, time
from multiprocessing import Pool
from lyap_ref import ky_dim

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'data', 'traj60')


def l96(N, Fc):
    def f(X, t):
        return (np.roll(X, -1, 0) - np.roll(X, 2, 0)) * np.roll(X, 1, 0) - X + Fc
    x0 = Fc * np.ones(N); x0[0] += 0.01; x0[N // 2] -= 0.013
    return f, x0


def rossler_ring(N, eps, a=0.2, b=0.2, c=5.7):
    om = np.linspace(0.97, 1.03, N)[:, None]

    def f(X, t):
        x, y, z = X[0::3], X[1::3], X[2::3]
        lap = np.roll(x, 1, 0) + np.roll(x, -1, 0) - 2 * x if N > 2 else (x[::-1] - x)
        out = np.empty_like(X)
        out[0::3] = -om * y - z + eps * lap
        out[1::3] = om * x + a * y
        out[2::3] = b + z * (x - c)
        return out
    rng = np.random.default_rng(N)
    x0 = np.ravel(np.stack([1 + rng.normal(size=N), rng.normal(size=N), 0.1 + 0 * rng.normal(size=N)], 1))
    return f, x0


def lorenz_chain(N, eps, s=10.0, beta=8 / 3):
    rho = np.linspace(27.0, 29.0, N)[:, None]

    def f(X, t):
        x, y, z = X[0::3], X[1::3], X[2::3]
        lap = np.zeros_like(x)
        lap[1:] += x[:-1] - x[1:]
        lap[:-1] += x[1:] - x[:-1]
        out = np.empty_like(X)
        out[0::3] = s * (y - x) + eps * lap
        out[1::3] = x * (rho - z) - y
        out[2::3] = x * y - beta * z
        return out
    rng = np.random.default_rng(10 + N)
    x0 = np.ravel(np.stack([1 + rng.normal(size=N), 1 + rng.normal(size=N), 20 + rng.normal(size=N)], 1))
    return f, x0


FAMILIES = {}
for N in (5, 6, 7, 8, 9, 10):
    FAMILIES[f'L96_N{N}_F8'] = ('Lorenz96Ring', lambda N=N: l96(N, 8.0))
for N in (8, 10):
    FAMILIES[f'L96_N{N}_F6'] = ('Lorenz96Ring', lambda N=N: l96(N, 6.0))
for N, e in ((2, 0.02), (2, 0.05), (3, 0.02), (3, 0.05), (4, 0.03)):
    FAMILIES[f'RosslerRing_N{N}_e{e}'] = ('RosslerRing', lambda N=N, e=e: rossler_ring(N, e))
for N, e in ((2, 0.5), (2, 1.5), (3, 0.5), (3, 1.5)):
    FAMILIES[f'LorenzChain_N{N}_e{e}'] = ('LorenzChain', lambda N=N, e=e: lorenz_chain(N, e))


def rk4(f, X, t, h):
    k1 = f(X, t); k2 = f(X + 0.5 * h * k1, t); k3 = f(X + 0.5 * h * k2, t); k4 = f(X + h * k3, t)
    return X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def run_samples(f, x, h, sub, n):
    out = np.empty((n, len(x)))
    X = x[:, None]
    for i in range(n):
        for _ in range(sub):
            X = rk4(f, X, 0.0, h)
        out[i] = X[:, 0]
    return out, X[:, 0]


def dominant_period(f, x0, h=0.01):
    xs, x = run_samples(f, x0, h, 1, 20000)            # transient
    xs, x = run_samples(f, x, h, 5, 20000)             # 1000 time units at dt=0.05
    S = (xs - xs.mean(0)) / (xs.std(0) + 1e-12)                       # power summed over coordinates
    P = (np.abs(np.fft.rfft(S * np.hanning(len(S))[:, None], axis=0)) ** 2).sum(1)
    s = S[:, 0]
    fr = np.fft.rfftfreq(len(s), d=5 * h)
    band = np.where(fr >= 0.1)[0]                      # oscillation band: periods <= 10 time units (excludes slow drifts)
    k = band[np.argmax(P[band])]
    return 1.0 / fr[k], x


def build(name):
    fam, mk = FAMILIES[name]
    f, x0 = mk()
    t0 = time.time()
    period, x = dominant_period(f, x0)
    dt = period / 60.0
    sub = int(np.ceil(dt / 0.01)); h = dt / sub
    trajs = []
    rng = np.random.default_rng(0)
    xs, x = run_samples(f, x, h, sub, 1200)
    for k in range(3):
        xk = x * (1 + 1e-3 * rng.normal(size=x.shape)) if k else x
        xs_k, _ = run_samples(f, xk, h, sub, 1200 + 30000)
        trajs.append(xs_k[1200:])
        x = xs_k[rng.integers(5000, 30000)]
    np.savez_compressed(os.path.join(OUT, name + '.npz'), X=np.stack(trajs).astype(np.float32), period=period, ppp=60)
    # Lyapunov spectrum (Benettin/QR with finite-perturbation clones), 400 periods
    d = len(x); Q = np.eye(d); xx = trajs[0][-1].astype(float)
    n_steps = int(400 * 60 * sub); logs = np.zeros(d)
    for i in range(n_steps):
        eps = 1e-8 * (1 + np.linalg.norm(xx))
        Y = rk4(f, np.concatenate([xx[:, None], xx[:, None] + eps * Q], 1), 0.0, h)
        xx = Y[:, 0]; V = (Y[:, 1:] - xx[:, None]) / eps
        Q, R = np.linalg.qr(V); dg = np.diag(R)
        logs += np.log(np.abs(dg)); sg = np.sign(dg); sg[sg == 0] = 1; Q = Q * sg
        if i == n_steps // 2:
            half = logs.copy()
    T = n_steps * h
    lam = np.sort(logs / T)[::-1]; lam1 = np.sort(half / (T / 2))[::-1]; lam2 = np.sort((logs - half) / (T / 2))[::-1]
    return dict(name=name, family=fam, lam=lam.tolist(), lam_half1=lam1.tolist(), lam_half2=lam2.tolist(), dky=ky_dim(lam),
                dky_h1=ky_dim(lam1), dky_h2=ky_dim(lam2), period=period, dt=h, spp=60 * sub, n_periods=400,
                rhs_kind='own', secs=time.time() - t0)


def lyap_only(name):
    """Benettin/QR spectrum from a saved trajectory file (same settings as build)."""
    fam, mk = FAMILIES[name]
    f, _ = mk()
    Z = np.load(os.path.join(OUT, name + '.npz'))
    period = float(Z['period']); dt = period / 60.0
    sub = int(np.ceil(dt / 0.01)); h = dt / sub
    t0 = time.time()
    xx = Z['X'][0][-1].astype(float); d = len(xx); Q = np.eye(d)
    n_steps = int(400 * 60 * sub); logs = np.zeros(d)
    for i in range(n_steps):
        eps = 1e-8 * (1 + np.linalg.norm(xx))
        Y = rk4(f, np.concatenate([xx[:, None], xx[:, None] + eps * Q], 1), 0.0, h)
        xx = Y[:, 0]; V = (Y[:, 1:] - xx[:, None]) / eps
        Q, R = np.linalg.qr(V); dg = np.diag(R)
        logs += np.log(np.abs(dg)); sg = np.sign(dg); sg[sg == 0] = 1; Q = Q * sg
        if i == n_steps // 2:
            half = logs.copy()
    T = n_steps * h
    lam = np.sort(logs / T)[::-1]; lam1 = np.sort(half / (T / 2))[::-1]; lam2 = np.sort((logs - half) / (T / 2))[::-1]
    return dict(name=name, family=fam, lam=lam.tolist(), lam_half1=lam1.tolist(), lam_half2=lam2.tolist(), dky=ky_dim(lam),
                dky_h1=ky_dim(lam1), dky_h2=ky_dim(lam2), period=period, dt=h, spp=60 * sub, n_periods=400,
                rhs_kind='own', secs=time.time() - t0)


if __name__ == '__main__':
    lyap_mode = len(sys.argv) > 1 and sys.argv[1] == '--lyap-only'
    names = (sys.argv[2:] if lyap_mode else sys.argv[1:]) or list(FAMILIES)
    res = {}
    with Pool(os.cpu_count()) as p:
        for r in p.imap_unordered(lyap_only if lyap_mode else build, names):
            res[r['name']] = r
            print(r['name'], np.round(r['lam'][:4], 4), round(r['dky'], 3), round(r['dky_h1'], 3), round(r['dky_h2'], 3), round(r['period'], 2), round(r['secs']), flush=True)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    fn = os.path.join(ROOT, 'results', 'ref_lyap_extra.json')
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(res); json.dump(old, open(fn, 'w'), indent=1)
