"""Measured records: the far-infrared NH3 laser of the Santa Fe competition (data set A, 10,093 samples) and
28 electronic Roessler oscillators recorded without coupling (Zenodo 10.5281/zenodo.3521009, network R1,
coupling index 0, three repetitions of 30,000 samples each).

Short records (N = 1000 and 2000) are cut from the measured series and converted to evidence exactly as the
simulated records. Each full series is also analysed as a long record (correlation-sum plateau over embedding
dimensions 6 to 8 and least-squares divergence slopes of Rosenstein and Kantz), which serves as the reference for the short records.
Output: data/windows_measured.npz, results/measured_longrecord.json
"""
import numpy as np, os, json, time, glob, zlib
from multiprocessing import Pool
from evidence import evidence, distance_stats, corr_from_hist, choose_tau, EDGES, M_LIST
import kantz

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, 'data', 'measured')


def series():
    out = {}
    out['laser'] = np.load(os.path.join(BASE, 'santafe_laser.npy')).astype(float)
    for rep in (1, 2, 3):
        A = np.load(os.path.join(BASE, 'erossler', f'ST_0_{rep}.npy')).astype(float)
        for c in range(A.shape[1]):
            out[f'erossler_o{c + 1:02d}_r{rep}'] = A[:, c]
    return out


def samples_per_period(x):
    from scipy.signal import welch
    f, P = welch(x - x.mean(), nperseg=min(4096, len(x) // 4))
    return float(1.0 / f[np.argmax(P[1:]) + 1])


def plateau_d2(s, tau):
    rng = np.random.default_rng(0)
    hist, npairs, div = distance_stats(s, tau, rng)
    vals = {}
    for m in M_LIST:
        C, lc, sl = corr_from_hist(hist[m], npairs[m])
        w = 12                                                       # 0.6 decade
        best = None
        for a in range(len(EDGES) - w):
            b = a + w
            if C[a] * npairs[m] < 2000 or C[b] > 0.05:
                continue
            seg = sl[a:b]
            if best is None or seg.std() < best[0]:
                best = (seg.std(), seg.mean())
        vals[m] = best[1] if best else np.nan
    return vals, div


def long_record(args):
    name, x = args
    s = (x - x.mean()) / x.std()
    tau = choose_tau(s); ppp = samples_per_period(s)
    d2m, div = plateau_d2(s, tau)
    # least-squares slope of the divergence curves from 0.1 to 0.6 dominant periods, over at least the steps 2 to 15
    k1, k2 = max(2, int(round(0.1 * ppp))), min(40, max(15, int(round(0.6 * ppp))))
    kk = np.arange(k1, k2 + 1)
    slope = lambda c: float(np.polyfit(kk, np.asarray(c, float)[k1:k2 + 1], 1)[0])
    ros = {m: slope(div[m]) for m in div}
    S = kantz.curves(s, seed=0)
    kz = {f'm{m}_e{e}': slope(S[a, b]) for a, m in enumerate(kantz.MS) for b, e in enumerate(kantz.EPS)}
    return name, dict(tau=int(tau), ppp=ppp, n=len(x), d2_by_m={str(m): float(v) for m, v in d2m.items()},
                      d2=float(np.nanmean([d2m[m] for m in (6, 7, 8)])), lam_rosenstein=ros, lam_kantz=kz, fit=[k1, k2])


def short_jobs(S):
    jobs = []
    for name, x in S.items():
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        if name == 'laser':
            for N in (1000, 2000):
                for st in range(0, len(x) - N + 1, N):
                    jobs.append((name, N, st, x[st:st + N]))
        else:
            for N in (1000, 2000):
                st = int(rng.integers(0, len(x) - N))
                jobs.append((name, N, st, x[st:st + N]))
    return jobs


def short(job):
    name, N, st, x = job
    x = (x - x.mean()) / x.std()
    f, aux = evidence(x, seed=st % 1000)
    return dict(name=name, N=N, st=st, feat=f, raw=x.astype(np.float32), tau=aux['tau'], slope=aux['slope'].astype(np.float32),
                logC=aux['logC'].astype(np.float32), takens=aux['takens'].astype(np.float32), gk_logT=aux['gk_logT'].astype(np.float32),
                div=aux['div'].astype(np.float32), npairs=aux['npairs'], ppp=samples_per_period(x))


def long_only():
    S = series()
    with Pool(os.cpu_count()) as p:
        LR = dict(p.imap_unordered(long_record, list(S.items())))
    json.dump(LR, open(os.path.join(ROOT, 'results', 'measured_longrecord.json'), 'w'), indent=1)
    print('laser', LR['laser'])


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['long']:
        long_only(); raise SystemExit
    S = series()
    t0 = time.time()
    with Pool(os.cpu_count()) as p:
        rows = list(p.imap(short, short_jobs(S), chunksize=4))
        print('short records', len(rows), round(time.time() - t0), flush=True)
        maxN = max(r['N'] for r in rows)
        raw = np.full((len(rows), maxN), np.nan, np.float32)
        for i, r in enumerate(rows):
            raw[i, :r['N']] = r['raw']
        np.savez_compressed(os.path.join(ROOT, 'data', 'windows_measured.npz'), F=np.array([r['feat'] for r in rows]), raw=raw,
                            name=np.array([r['name'] for r in rows]), N=np.array([r['N'] for r in rows]), st=np.array([r['st'] for r in rows]),
                            ppp=np.array([r['ppp'] for r in rows]), tau=np.array([r['tau'] for r in rows]), noise=np.full(len(rows), np.nan),
                            slope=np.array([r['slope'] for r in rows]), logC=np.array([r['logC'] for r in rows]), takens=np.array([r['takens'] for r in rows]),
                            gk_logT=np.array([r['gk_logT'] for r in rows]), div=np.array([r['div'] for r in rows]), npairs=np.array([r['npairs'] for r in rows]))
        LR = dict(p.imap_unordered(long_record, list(S.items())))
        print('long records', len(LR), round(time.time() - t0), flush=True)
    json.dump(LR, open(os.path.join(ROOT, 'results', 'measured_longrecord.json'), 'w'), indent=1)
    print('laser', LR['laser'])
