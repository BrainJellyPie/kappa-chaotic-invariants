"""Mackey-Glass delay equation dx/dt = 0.2 x(t-tau) / (1 + x(t-tau)^10) - 0.1 x(t), out-of-library test.

Method of steps with RK4 (h = 0.05, delayed values at half steps by linear interpolation of the stored
history). The discretised system is a smooth map on R^(M+1) (current value plus M history samples), so
the leading Lyapunov exponents follow from Benettin/QR with k finite-perturbation clones of that map.
Saved like the other systems: 3 trajectories x 30,000 samples at 60 points per dominant period.
"""
import numpy as np, os, sys, json, time
from multiprocessing import Pool
from lyap_ref import ky_dim

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'data', 'traj60_mg')
os.makedirs(OUT, exist_ok=True)
H = 0.05


def step(S, M):
    """One RK4 step of the discretised DDE. S: (M+1, B) with S[0] = x(t), S[1:] = x(t - tau), ..., x(t - h)."""
    x = S[0]; xd0 = S[1]; xd1 = S[2] if M > 1 else S[0]
    xdh = 0.5 * (xd0 + xd1)
    g = lambda xx, xd: 0.2 * xd / (1 + xd ** 10) - 0.1 * xx
    k1 = g(x, xd0); k2 = g(x + 0.5 * H * k1, xdh); k3 = g(x + 0.5 * H * k2, xdh); k4 = g(x + H * k3, xd1)
    xn = x + H / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    Sn = np.empty_like(S)
    Sn[0] = xn
    Sn[1:-1] = S[2:]
    Sn[-1] = x
    return Sn


def build(tau, k_lyap=10, n_periods_lyap=300):
    M = int(round(tau / H))
    t0 = time.time()
    S = np.full((M + 1, 1), 0.9); S[0] = 1.0
    for _ in range(int(2000 / H)):
        S = step(S, M)
    # dominant period from 2000 time units
    xs = np.empty(int(2000 / H) // 10)
    for i in range(len(xs)):
        for _ in range(10):
            S = step(S, M)
        xs[i] = S[0, 0]
    s = xs - xs.mean(); P = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2; fr = np.fft.rfftfreq(len(s), d=10 * H)
    period = 1.0 / fr[np.argmax(P[3:]) + 3]
    sub = int(round(period / 60 / H)); dts = sub * H
    trajs = []
    rng = np.random.default_rng(int(tau))
    for k in range(3):
        if k:
            S = S * (1 + 1e-3 * rng.normal(size=S.shape))
            for _ in range(int(500 / H)):
                S = step(S, M)
        out = np.empty(30000)
        for i in range(30000):
            for _ in range(sub):
                S = step(S, M)
            out[i] = S[0, 0]
        trajs.append(out[:, None])
    np.savez_compressed(os.path.join(OUT, f'MackeyGlass_tau{tau}.npz'), X=np.stack(trajs).astype(np.float32), period=dts * 60, ppp=60)
    # leading Lyapunov exponents of the discretised map
    Q = np.linalg.qr(np.random.default_rng(1).normal(size=(M + 1, k_lyap)))[0]
    x = S[:, 0].copy(); logs = np.zeros(k_lyap)
    n_steps = int(n_periods_lyap * period / H)
    half = None
    for i in range(n_steps):
        eps = 1e-8 * (1 + np.linalg.norm(x))
        Y = step(np.concatenate([x[:, None], x[:, None] + eps * Q], 1), M)
        x = Y[:, 0]; V = (Y[:, 1:] - x[:, None]) / eps
        if i % 5 == 4 or i == n_steps - 1:
            Q, R = np.linalg.qr(V); dg = np.diag(R); logs += np.log(np.abs(dg))
            sg = np.sign(dg); sg[sg == 0] = 1; Q = Q * sg
        else:
            Q = V
        if i == n_steps // 2 - 1:
            half = logs.copy()
    T = n_steps * H
    lam = np.sort(logs / T)[::-1]
    lam1 = np.sort(half / (T / 2))[::-1]; lam2 = np.sort((logs - half) / (T / 2))[::-1]
    return dict(name=f'MackeyGlass_tau{tau}', tau=tau, family='MackeyGlass', lam=lam.tolist(), lam_half1=lam1.tolist(), lam_half2=lam2.tolist(),
                dky=ky_dim(lam), dky_h1=ky_dim(lam1), dky_h2=ky_dim(lam2), period=dts * 60, dt=H, secs=time.time() - t0)


if __name__ == '__main__':
    taus = [int(a) for a in sys.argv[1:]] or [17, 20, 23, 26, 30]
    res = {}
    with Pool(os.cpu_count()) as p:
        for r in p.imap_unordered(build, taus):
            res[r['name']] = r
            print(r['name'], np.round(r['lam'][:5], 5), round(r['dky'], 3), round(r['dky_h1'], 3), round(r['dky_h2'], 3), round(r['period'], 1), round(r['secs']), flush=True)
    json.dump(res, open(os.path.join(ROOT, 'results', 'ref_lyap_mg.json'), 'w'), indent=1)
