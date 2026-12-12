"""Short noisy scalar windows and their physics evidence.

Sets (all windows come from the long clean trajectories in data/traj60*, sampled at 60 points/period):
  main   : 30 pts/period, N in {1000, 2000}, noise in {0, .05, .10, .20}, 3 trajectories x 3 observables
  length : 30 pts/period, N in {500, 4000}, noise in {0, .10}, 3 trajectories x 1 observable (test only)
  noise30: 30 pts/period, N in {1000, 2000}, noise .30,        3 trajectories x 1 observable (test only)
  rate   : 15, 20 and 60 pts/period, N = 2000, noise in {0, .10}, 3 trajectories x 1 observable (test only)
  mg     : Mackey-Glass tau sweep, 30 pts/period, N in {1000, 2000}, noise in {0,.05,.10,.20}, 3 traj x 3 windows
Noise is i.i.d. Gaussian with standard deviation sigma x (window std); each clean window is shared by
its noise variants (paired design). Output: data/windows_<set>.npz
"""
import numpy as np, os, sys, json, glob, time, warnings, zlib
from multiprocessing import Pool
warnings.filterwarnings('ignore')
from evidence import evidence

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = json.load(open(os.path.join(ROOT, 'results', 'library.json')))


def plan(setname):
    jobs = []
    if setname == 'sweep':
        for fn in sorted(glob.glob(os.path.join(ROOT, 'data', 'traj60_sweep', '*.npz'))):
            name = os.path.basename(fn)[:-4]
            rng = np.random.default_rng(zlib.crc32(name.encode()))
            for tr in range(3):
                for N in (1000, 2000):
                    st = int(rng.integers(0, 15000 - N))
                    seed = int(rng.integers(1e9))
                    # obs 0: x of the first oscillator; obs -1: sum of the x coordinates of both oscillators
                    for ob in (0, -1):
                        jobs.append(dict(name=name, fn=fn, traj=tr, obs=ob, dec=2, N=N, st=st, noises=(0.0, 0.10), seed=seed))
        return jobs
    if setname == 'mg':
        for fn in sorted(glob.glob(os.path.join(ROOT, 'data', 'traj60_mg', '*.npz'))):
            name = os.path.basename(fn)[:-4]
            rng = np.random.default_rng(zlib.crc32(name.encode()))
            for tr in range(3):
                for N in (1000, 2000):
                    for rep in range(3):
                        st = int(rng.integers(0, 15000 - N))
                        jobs.append(dict(name=name, fn=fn, traj=tr, obs=0, dec=2, N=N, st=st, noises=(0.0, 0.05, 0.10, 0.20), seed=int(rng.integers(1e9))))
        return jobs
    for name, info in LIB['systems'].items():
        fn = info['file']
        rng = np.random.default_rng(zlib.crc32((name + setname).encode()))
        obs = info['observables']
        for tr in range(3):
            if setname == 'main':
                for ob in obs:
                    for N in (1000, 2000):
                        st = int(rng.integers(0, 15000 - N))
                        jobs.append(dict(name=name, fn=fn, traj=tr, obs=ob, dec=2, N=N, st=st, noises=(0.0, 0.05, 0.10, 0.20), seed=int(rng.integers(1e9))))
            elif setname == 'length':
                for N in (500, 4000):
                    st = int(rng.integers(0, 15000 - N))
                    jobs.append(dict(name=name, fn=fn, traj=tr, obs=obs[tr % len(obs)], dec=2, N=N, st=st, noises=(0.0, 0.10), seed=int(rng.integers(1e9))))
            elif setname == 'noise30':
                for N in (1000, 2000):
                    st = int(rng.integers(0, 15000 - N))
                    jobs.append(dict(name=name, fn=fn, traj=tr, obs=obs[tr % len(obs)], dec=2, N=N, st=st, noises=(0.30,), seed=int(rng.integers(1e9))))
            elif setname == 'rate':
                for dec in (4, 3, 1):
                    N = 2000
                    st = int(rng.integers(0, 30000 // dec - N))
                    jobs.append(dict(name=name, fn=fn, traj=tr, obs=obs[tr % len(obs)], dec=dec, N=N, st=st, noises=(0.0, 0.10), seed=int(rng.integers(1e9))))
            elif setname == 'color':
                for N in (2000,):
                    for kind in ('ar1_2', 'ar1_10', 'pink'):
                        st = int(rng.integers(0, 15000 - N))
                        jobs.append(dict(name=name, fn=fn, traj=tr, obs=obs[tr % len(obs)], dec=2, N=N, st=st, noises=(0.05, 0.10, 0.20),
                                         kind=kind, seed=int(rng.integers(1e9))))
            elif setname == 'lowrate':
                for dec in (8, 7):
                    for N in (1000, 2000):
                        st = int(rng.integers(0, 30000 // dec - N))
                        jobs.append(dict(name=name, fn=fn, traj=tr, obs=obs[tr % len(obs)], dec=dec, N=N, st=st, noises=(0.0, 0.05, 0.10),
                                         seed=int(rng.integers(1e9))))
    return jobs


def noise_sequence(kind, n, rng):
    """Unit-variance measurement noise: white, AR(1) with correlation time of 2 or 10 samples, or 1/f."""
    xi = rng.normal(size=n)
    if kind == 'white':
        return xi
    if kind.startswith('ar1_'):
        phi = np.exp(-1.0 / float(kind[4:]))
        e = np.empty(n); e[0] = xi[0]
        for t in range(1, n):
            e[t] = phi * e[t - 1] + np.sqrt(1 - phi ** 2) * xi[t]
        return e / e.std()
    if kind == 'pink':
        F = np.fft.rfft(xi); fr = np.fft.rfftfreq(n); fr[0] = fr[1]
        e = np.fft.irfft(F / np.sqrt(fr), n)
        return (e - e.mean()) / e.std()
    raise ValueError(kind)


_cache = {}


def run(job):
    fn = job['fn']
    if fn not in _cache:
        _cache.clear(); _cache[fn] = np.load(fn)['X']
    X = _cache[fn]
    if job['obs'] == -1:                                 # sum of the first coordinates of two coupled oscillators
        s = (X[job['traj'], ::job['dec'], 0] + X[job['traj'], ::job['dec'], 3]).astype(float)
    else:
        s = X[job['traj'], ::job['dec'], job['obs']].astype(float)
    w = s[job['st']:job['st'] + job['N']]
    w = (w - w.mean()) / w.std()
    rng = np.random.default_rng(job['seed'])
    eps = noise_sequence(job.get('kind', 'white'), job['N'], rng)
    out = []
    for nz in job['noises']:
        x = w + nz * eps
        x = (x - x.mean()) / x.std()
        t0 = time.time()
        f, aux = evidence(x, seed=job['seed'] % 1000)
        out.append(dict(name=job['name'], traj=job['traj'], obs=job['obs'], ppp=60 / job['dec'], N=job['N'], st=job['st'], noise=nz,
                        kind=job.get('kind', 'white'),
                        feat=f, raw=x.astype(np.float32), tau=aux['tau'], secs=time.time() - t0,
                        slope=aux['slope'].astype(np.float32), logC=aux['logC'].astype(np.float32), takens=aux['takens'].astype(np.float32),
                        gk_logT=aux['gk_logT'].astype(np.float32), div=aux['div'].astype(np.float32), npairs=aux['npairs']))
    return out


if __name__ == '__main__':
    setname = sys.argv[1]
    jobs = plan(setname)
    jobs.sort(key=lambda j: j['fn'])
    print(setname, len(jobs), 'clean windows', flush=True)
    t0 = time.time(); rows = []
    with Pool(os.cpu_count()) as p:
        for i, r in enumerate(p.imap(run, jobs, chunksize=4)):
            rows += r
            if i % 200 == 0:
                print(i, len(rows), round(time.time() - t0), flush=True)
    maxN = max(r['N'] for r in rows)
    raw = np.full((len(rows), maxN), np.nan, np.float32)
    for i, r in enumerate(rows):
        raw[i, :r['N']] = r['raw']
    np.savez_compressed(os.path.join(ROOT, 'data', f'windows_{setname}.npz'),
                        F=np.array([r['feat'] for r in rows]), raw=raw,
                        name=np.array([r['name'] for r in rows]), traj=np.array([r['traj'] for r in rows]), obs=np.array([r['obs'] for r in rows]),
                        ppp=np.array([r['ppp'] for r in rows]), N=np.array([r['N'] for r in rows]), st=np.array([r['st'] for r in rows]),
                        noise=np.array([r['noise'] for r in rows]), kind=np.array([r['kind'] for r in rows]),
                        tau=np.array([r['tau'] for r in rows]), secs=np.array([r['secs'] for r in rows]),
                        slope=np.array([r['slope'] for r in rows]), logC=np.array([r['logC'] for r in rows]), takens=np.array([r['takens'] for r in rows]),
                        gk_logT=np.array([r['gk_logT'] for r in rows]), div=np.array([r['div'] for r in rows]), npairs=np.array([r['npairs'] for r in rows]))
    print('done', len(rows), round(time.time() - t0), flush=True)
