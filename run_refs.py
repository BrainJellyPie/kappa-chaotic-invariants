"""Driver for the Benettin/QR Lyapunov spectra for every generated dysts system (400 periods)."""
import numpy as np, os, json, glob, sys, time, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
from lyap_ref import spectrum

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTF = os.path.join(ROOT, 'results', 'ref_lyap.json')


def job(name):
    try:
        r = spectrum(name, periods=400)
        return name, r
    except Exception as e:
        return name, dict(error=str(e)[:200])


if __name__ == '__main__':
    import dysts.flows  # noqa
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(ROOT, 'data', 'traj60', '*.npz')))
    names = [n for n in names if not (n.startswith('L96_') or n.startswith('RosslerRing') or n.startswith('LorenzChain'))]
    res = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    pending = [n for n in names if n not in res]
    print(len(pending), 'systems to do', flush=True)
    t0 = time.time()
    with Pool(os.cpu_count()) as p:
        for name, r in p.imap_unordered(job, pending):
            res[name] = r
            if r is not None and 'lam' in r:
                print(name, np.round(r['lam'][:4], 4), round(r['dky'], 3), round(r['secs']), r['rhs_kind'], round(time.time() - t0), flush=True)
            else:
                print(name, 'FAILED', r, flush=True)
            json.dump(res, open(OUTF, 'w'))
    print('done', round(time.time() - t0))
