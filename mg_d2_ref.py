"""Reference D2 for the Mackey-Glass sweep: GP on long clean delay embeddings (scalar system).
45,000 samples at 30 points/period, lag from the 1/e autocorrelation time, m = 4..12; the reference is the
mean of the scaling-window slopes over m = 9..12 (saturated regime), the spread over m is the uncertainty."""
import numpy as np, glob, os, json
from d2_ref import corr_hist, scaling_d2
from evidence import choose_tau

ROOT = os.path.dirname(os.path.abspath(__file__))
out = {}
for fn in sorted(glob.glob(os.path.join(ROOT, 'data', 'traj60_mg', '*.npz'))):
    name = os.path.basename(fn)[:-4]
    X = np.load(fn)['X'][:, ::2, 0].astype(float)
    X = (X - X.mean()) / X.std()
    tau = choose_tau(X[0])
    per_m = {}
    for m in range(4, 13):
        L = X.shape[1] - (m - 1) * tau
        E = np.stack([np.stack([X[k, j * tau:j * tau + L] for j in range(m)], 1) for k in range(3)])
        C, tot = corr_hist(E / np.sqrt(m), 4000, np.random.default_rng(m))
        r_ = scaling_d2(C, tot)
        per_m[m] = r_[0]
        if m == 10:
            curves = dict(win=[float(r_[2][0]), float(r_[2][1])], slope=r_[4].tolist(), logC=np.log10(np.maximum(C, 1e-300)).tolist(), total=float(tot))
    sat = [per_m[m] for m in range(9, 13)]
    out[name] = dict(d2=float(np.mean(sat)), d2_sd=float(np.std(sat)), per_m={str(k): float(v) for k, v in per_m.items()}, tau_emb=tau, **curves)
    print(name, round(out[name]['d2'], 3), round(out[name]['d2_sd'], 3), {k: round(v, 2) for k, v in per_m.items()}, flush=True)
json.dump(out, open(os.path.join(ROOT, 'results', 'ref_d2_mg.json'), 'w'), indent=1)
