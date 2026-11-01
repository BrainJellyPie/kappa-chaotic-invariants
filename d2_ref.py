"""Reference correlation dimension D2 from long clean full-state trajectories (Grassberger-Procaccia).

3 trajectories x 15,000 samples (30 points per period, 1,500 periods in total), coordinates z-scored,
4,000 reference points against all 45,000 points, Theiler window of one period. The scaling region is
the 0.8-decade window of radii with the flattest local slope among windows with at least 2,000 pairs
below the lower radius and C(r) <= 0.05 at the upper radius. D2 is the mean local slope there.
The per-trajectory spread and the spread over the five flattest windows are stored as uncertainty.
"""
import numpy as np, os, sys, glob, json, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
EDGES = np.arange(-4.0, 1.6, 0.02)          # log10 radius bin edges
W_DEC = 0.8                                 # width (decades) of a scaling window
THEILER = 30


def corr_hist(trajs, nref, rng):
    """Histogram of log10 pair distances between nref reference points and all points (Theiler-masked)."""
    T, N, d = trajs.shape
    allp = trajs.reshape(-1, d).astype(np.float64)
    tid = np.repeat(np.arange(T), N); pos = np.tile(np.arange(N), T)
    ref = np.sort(rng.choice(T * N, nref, replace=False))
    H = np.zeros(len(EDGES) + 1); total = 0
    for c in range(0, nref, 200):
        r = ref[c:c + 200]
        D2 = ((allp[r][:, None, :] - allp[None, :, :]) ** 2).sum(-1)
        bad = (tid[r][:, None] == tid[None, :]) & (np.abs(pos[r][:, None] - pos[None, :]) <= THEILER)
        d = D2[~bad]
        total += d.size
        lg = 0.5 * np.log10(d + 1e-300)
        H += np.bincount(np.clip(np.searchsorted(EDGES, lg), 0, len(EDGES)), minlength=len(EDGES) + 1)
    C = np.cumsum(H)[:-1] / total            # C(r) at each edge (fraction of pairs with distance < r)
    return C, total


def scaling_d2(C, total, min_pairs=2000, cmax=0.05):
    lr = EDGES
    lc = np.log10(np.maximum(C, 1e-300))
    slope = np.gradient(lc, lr)
    k = 5
    sm = np.convolve(slope, np.ones(k) / k, mode='same')
    w = int(round(W_DEC / 0.02))
    cands = []
    for a in range(0, len(lr) - w):
        b = a + w
        if C[a] * total < min_pairs or C[b] > cmax:
            continue
        seg = sm[a:b + 1]
        cands.append((np.std(seg), np.mean(seg), lr[a], lr[b]))
    if not cands:
        return np.nan, np.nan, (np.nan, np.nan), lr, sm
    cands.sort()
    best = cands[0]
    alt = [c[1] for c in cands if c[0] <= 2.0 * best[0] + 1e-3]       # all near-flat windows
    return best[1], np.std(alt), (best[2], best[3]), lr, sm


def run(fn):
    name = os.path.basename(fn)[:-4]
    Z = np.load(fn)
    X = Z['X'][:, ::2, :].astype(np.float64)                      # 60 -> 30 points per period
    keep = X.reshape(-1, X.shape[-1]).std(0) > 1e-8
    X = X[:, :, keep]
    X = (X - X.reshape(-1, X.shape[-1]).mean(0)) / X.reshape(-1, X.shape[-1]).std(0)
    rng = np.random.default_rng(0)
    t0 = time.time()
    C, tot = corr_hist(X, 4000, rng)
    d2, d2_alt_sd, win, lr, sm = scaling_d2(C, tot)
    per = []
    for k in range(X.shape[0]):
        Ck, tk = corr_hist(X[k:k + 1], 1500, np.random.default_rng(k + 1))
        per.append(scaling_d2(Ck, tk)[0])
    return dict(name=name, d2=float(d2), d2_win_sd=float(d2_alt_sd), d2_traj=[float(p) for p in per],
                d2_traj_sd=float(np.nanstd(per)), win=[float(win[0]), float(win[1])], dim=int(X.shape[-1]),
                logC=np.log10(np.maximum(C, 1e-300)).tolist(), slope=sm.tolist(), secs=time.time() - t0)


if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'traj60', '*.npz')))
    if len(sys.argv) > 1:
        files = [f for f in files if os.path.basename(f)[:-4] in sys.argv[1:]]
        for f in files:
            r = run(f)
            print(r['name'], round(r['d2'], 3), 'win_sd', round(r['d2_win_sd'], 3), 'traj', np.round(r['d2_traj'], 3), 'win', np.round(r['win'], 2), round(r['secs'], 1))
        sys.exit()
    out = {}
    with Pool(os.cpu_count()) as p:
        for r in p.imap_unordered(run, files):
            out[r['name']] = r
            print(r['name'], round(r['d2'], 3), round(r['d2_traj_sd'], 3), flush=True)
    json.dump(out, open(os.path.join(ROOT, 'results', 'ref_d2.json'), 'w'))
