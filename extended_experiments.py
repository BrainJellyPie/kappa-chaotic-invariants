"""Further experiments: projection of every method, nested selection of the settings, coarse sampling, colored noise, coupled Roessler pair and measured systems.  python extended_experiments.py <part> [...]

parts:
  factorial  the weighted projection applied to the joint estimates of the competing methods
  nested     head settings selected by an inner cross-validation over the training systems
  lowrate    library extended with records at 7.5 and 8.6 samples per period (held-out systems)
  colorext   library extended with colored-noise records of the training systems
  sweep      coupled Roessler pair over the coupling strength, KAPPA trained without the Roessler-ring family
  measured   far-infrared laser and electronic Roessler oscillators, KAPPA trained on the whole library
Outputs: results/rev_<part>.npz|json
"""
import numpy as np, os, sys, json, time, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from protocol import ROOT, load_library, targets, stratified_system_folds
from kappa_model import fit_predict, oof_scales, weights_for, project, violations
import classical as CL
from evidence import compact_columns
from run_all_kappa_experiments import load_sets, cell_of, tuned, NOISES
COLS, GROUPS = compact_columns()
RES = os.path.join(ROOT, 'results')
LIB = load_library()
loglam = lambda v: np.log(np.clip(v, 1e-4, None))


def load_extra(setname, with_targets=True):
    Z = np.load(os.path.join(ROOT, 'data', f'windows_{setname}.npz'), allow_pickle=True)
    d = {k: Z[k] for k in Z.files if k != 'raw'}
    d['raw'] = Z['raw']
    d['F'] = np.nan_to_num(d['F'][:, COLS].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if with_targets:
        d['Y'] = targets(d['name'], d['ppp'], LIB)
    return d


def residual_weights(P, Y, noise, train):
    """Per-noise-level weights 1 / MAE^2 of a method, from its held-out errors on the training systems."""
    sc = {}
    for nz in np.unique(noise[train]):
        m = train & (noise == nz)
        sc[float(nz)] = np.maximum(np.nanmean(np.abs(P[m] - Y[m]), 0), 1e-3)
    return sc


# ----------------------------------------------------------------------------------------- factorial
def part_factorial(D):
    d = D['main']; Y = d['Y']; nm = d['name']; noise = d['noise']
    fold = stratified_system_folds(LIB, seed=0); fm = np.array([fold[n] for n in nm])
    C = np.load(os.path.join(RES, 'pred_classical.npz'))
    ML = {m: np.load(os.path.join(RES, f'pred_{m}_r0.npz'))['main'] for m in ('catch22', 'cnn', 'minirocket')}
    K0 = np.load(os.path.join(RES, 'pred_kappa_r0.npz'))
    singles = {0: {'Tuned GP': C['GP-tuned|main'], 'Tuned Takens ML': C['Takens-tuned|main'], 'Tuned Diks GKA': C['Diks-tuned|main'],
                   'Bias-corrected GP': C['GP-tuned+recal|main'], 'Bias-corrected Takens ML': C['Takens-tuned+recal|main']},
               1: {'Tuned GP': C['GP-tuned(DKY)|main'], 'Tuned Takens ML': C['Takens-tuned(DKY)|main'],
                   'Bias-corrected GP': C['GP-tuned+recal(DKY)|main'], 'Bias-corrected Takens ML': C['Takens-tuned+recal(DKY)|main']},
               2: {'Tuned Rosenstein': C['Rosenstein-tuned|main'], 'Tuned Kantz': C['Kantz-tuned|main']},
               3: {'Tuned Rosenstein': C['Rosenstein-tuned(h)|main'], 'Tuned Kantz': C['Kantz-tuned(h)|main']}}
    for k in range(4):
        for m, lab in (('catch22', 'catch22 + GBM'), ('cnn', 'InceptionTime'), ('minirocket', 'MiniRocket + ridge')):
            singles[k][lab] = ML[m][:, k]
    best = {k: min(singles[k], key=lambda m: np.nanmean(np.abs(singles[k][m] - Y[:, k]))) for k in range(4)}
    combos = {'Strongest competitor for each invariant': np.stack([singles[k][best[k]] for k in range(4)], 1),
              'Tuned classical estimators': np.stack([C['Takens-tuned|main'], C['Takens-tuned(DKY)|main'], C['Kantz-tuned|main'], C['Kantz-tuned(h)|main']], 1),
              'catch22 + GBM': ML['catch22'], 'InceptionTime': ML['cnn'], 'MiniRocket + ridge': ML['minirocket']}
    out = {'best_single': {str(k): best[k] for k in range(4)}}
    for name, P in combos.items():
        Q = np.full_like(P, np.nan)
        for f in range(5):
            tr, te = fm != f, fm == f
            sc = residual_weights(P, Y, noise, tr)
            ok = te & np.isfinite(P).all(1)
            Q[ok] = project(P[ok], weights_for(noise[ok], sc))
        out[name] = dict(mae_raw=np.nanmean(np.abs(P - Y), 0).tolist(), mae_proj=np.nanmean(np.abs(Q - Y), 0).tolist(),
                         viol_raw=violations(P[np.isfinite(P).all(1)]), viol_proj=violations(Q[np.isfinite(Q).all(1)]))
        print(name, np.round(out[name]['mae_raw'], 3), np.round(out[name]['mae_proj'], 3), out[name]['viol_raw']['any'], flush=True)
    out['KAPPA heads'] = dict(mae_raw=np.nanmean(np.abs(K0['raw_main'] - Y), 0).tolist(), mae_proj=np.nanmean(np.abs(K0['proj_main'] - Y), 0).tolist(),
                              viol_raw=violations(K0['raw_main']), viol_proj=violations(K0['proj_main']))
    json.dump(out, open(os.path.join(RES, 'ext_factorial.json'), 'w'), indent=1)


# -------------------------------------------------------------------------------------------- nested
GRID = {'200 iterations, rate 0.1, 31 leaves': dict(max_iter=200, lr=0.1, leaves=31),
        '100 iterations, rate 0.1, 31 leaves': dict(max_iter=100, lr=0.1, leaves=31),
        '400 iterations, rate 0.05, 31 leaves': dict(max_iter=400, lr=0.05, leaves=31),
        '200 iterations, rate 0.1, 15 leaves': dict(max_iter=200, lr=0.1, leaves=15)}


def part_nested(D):
    d = D['main']; F, Y, nm = d['F'], d['Y'], d['name']
    fold = stratified_system_folds(LIB, seed=0); fm = np.array([fold[n] for n in nm])
    P = np.zeros_like(Y); chosen = {}
    t0 = time.time()
    for f in range(5):
        tr = np.where(fm != f)[0]; te = fm == f
        inner = {g: np.zeros(4) for g in GRID}
        for itr, ival in GroupKFold(n_splits=3).split(tr, groups=nm[tr]):
            a, b = tr[itr], tr[ival]
            for g, kw in GRID.items():
                pr, _ = fit_predict(F[a], Y[a], F[b], seed=0, n_seeds=1, **kw)
                inner[g] += np.nanmean(np.abs(pr - Y[b]), 0) / 3
        sel = [min(GRID, key=lambda g: inner[g][k]) for k in range(4)]
        chosen[f] = dict(selected=sel, inner={g: v.tolist() for g, v in inner.items()})
        for k in range(4):
            pr, _ = fit_predict(F[tr], Y[tr][:, [k]], F[te], seed=0, **GRID[sel[k]])
            P[te, k] = pr[:, 0]
        print('nested fold', f, sel, round(time.time() - t0), flush=True)
    ref = os.path.join(RES, 'pred_kappa_ref_r0.npz')
    same = os.environ.get('KAPPA_SEEDS', '3') != '3' and os.path.exists(ref)
    K0 = np.load(ref if same else os.path.join(RES, 'pred_kappa_r0.npz'))['raw_main']  # fixed settings, trained like the nested models
    out = dict(chosen=chosen, mae_nested=np.nanmean(np.abs(P - Y), 0).tolist(), mae_fixed=np.nanmean(np.abs(K0 - Y), 0).tolist())
    json.dump(out, open(os.path.join(RES, 'ext_nested.json'), 'w'), indent=1)
    np.savez(os.path.join(RES, 'ext_nested.npz'), raw=P)


# ------------------------------------------------------------------------------------------- lowrate
def part_lowrate(D):
    dm, dl = D['main'], load_extra('lowrate')
    fold = stratified_system_folds(LIB, seed=0)
    fm = np.array([fold[n] for n in dm['name']]); fl = np.array([fold[n] for n in dl['name']])
    F = np.vstack([dm['F'], dl['F']]); Y = np.vstack([dm['Y'], dl['Y']]); nm = np.concatenate([dm['name'], dl['name']])
    nz = np.concatenate([dm['noise'], dl['noise']]); ff = np.concatenate([fm, fl]); is_l = np.r_[np.zeros(len(fm), bool), np.ones(len(fl), bool)]
    out = {k: np.full((len(fl), 4), np.nan) for k in ('raw_main', 'proj_main', 'raw_ext', 'proj_ext')}
    cls = {m: np.full(len(fl), np.nan) for m in ('GP-tuned', 'Takens-tuned', 'GP-tuned(DKY)', 'Takens-tuned(DKY)', 'Rosenstein-tuned', 'Rosenstein-tuned(h)')}
    gp, _ = CL.gp_grid(dl['slope'].astype(np.float64)); tk, _ = CL.takens_grid(dl['takens'].astype(np.float64)); ro, _ = CL.rosenstein_grid(dl['div'].astype(np.float64))
    cand = dict(gp=gp, takens=tk, ros=ro)
    cl = cell_of(dl['noise'], dl['N'])
    spec = {'GP-tuned': ('gp', 0, None), 'Takens-tuned': ('takens', 0, None), 'GP-tuned(DKY)': ('gp', 1, None), 'Takens-tuned(DKY)': ('takens', 1, None),
            'Rosenstein-tuned': ('ros', 2, loglam), 'Rosenstein-tuned(h)': ('ros', 3, loglam)}
    t0 = time.time()
    for f in range(5):
        te = fl == f
        for tag, tr in (('main', (ff != f) & ~is_l), ('ext', ff != f)):
            P, _ = fit_predict(F[tr], Y[tr], dl['F'][te], seed=0)
            sc, _ = oof_scales(F[tr], Y[tr], nm[tr], nz[tr], seed=0, max_iter=60, lr=0.2)
            W = weights_for(dl['noise'][te], sc)
            out[f'raw_{tag}'][te] = P; out[f'proj_{tag}'][te] = project(P, W)
        trl = fl != f                                   # classical settings selected on the low-rate records of the training systems
        for m, (key, col, tf) in spec.items():
            p, _ = tuned(cand[key], dl['Y'][:, col], trl, cl, cand[key][te], cl[te], tf)
            cls[m][te] = p
        print('lowrate fold', f, round(time.time() - t0), flush=True)
    np.savez(os.path.join(RES, 'ext_lowrate.npz'), **out, **{f'cls|{m}': v for m, v in cls.items()})


# --------------------------------------------------------------------------------------------- colored noise, extended library
def part_colorext(D):
    """Library extended with colored-noise records of the training systems; classical settings tuned per noise kind and level."""
    dm, dc = D['main'], load_extra('color')
    fold = stratified_system_folds(LIB, seed=0)
    fm = np.array([fold[n] for n in dm['name']]); fc = np.array([fold[n] for n in dc['name']])
    F = np.vstack([dm['F'], dc['F']]); Y = np.vstack([dm['Y'], dc['Y']]); nm = np.concatenate([dm['name'], dc['name']])
    nz = np.concatenate([dm['noise'], dc['noise']]); ff = np.concatenate([fm, fc])
    out = {k: np.full((len(fc), 4), np.nan) for k in ('raw_ext', 'proj_ext')}
    names = ('GP-tuned', 'Takens-tuned', 'Takens-tuned(DKY)', 'Kantz-tuned', 'Kantz-tuned(h)')
    cls = {m: np.full(len(fc), np.nan) for m in names}
    gp, _ = CL.gp_grid(dc['slope'].astype(np.float64)); tk, _ = CL.takens_grid(dc['takens'].astype(np.float64))
    kz, _ = CL.kantz_grid(np.load(os.path.join(ROOT, 'data', 'kantz_color.npz'))['S'].astype(np.float64))
    cand = dict(gp=gp, takens=tk, kantz=kz)
    cl = np.array([f'{k}_{v:.2f}' for k, v in zip(dc['kind'].astype(str), dc['noise'])])
    spec = {'GP-tuned': ('gp', 0, None), 'Takens-tuned': ('takens', 0, None), 'Takens-tuned(DKY)': ('takens', 1, None),
            'Kantz-tuned': ('kantz', 2, loglam), 'Kantz-tuned(h)': ('kantz', 3, loglam)}
    t0 = time.time()
    for f in range(5):
        te = fc == f; tr = ff != f
        P, _ = fit_predict(F[tr], Y[tr], dc['F'][te], seed=0)
        sc, _ = oof_scales(F[tr], Y[tr], nm[tr], nz[tr], seed=0, max_iter=60, lr=0.2)
        W = weights_for(dc['noise'][te], sc)
        out['raw_ext'][te] = P; out['proj_ext'][te] = project(P, W)
        trc = fc != f
        for m, (key, col, tf) in spec.items():
            cls[m][te], _ = tuned(cand[key], dc['Y'][:, col], trc, cl, cand[key][te], cl[te], tf)
        print('colorext fold', f, round(time.time() - t0), flush=True)
    np.savez(os.path.join(RES, 'ext_colorext.npz'), **out, **{f'cls|{m}': v for m, v in cls.items()})


# --------------------------------------------------------------------------------------------- sweep
def part_sweep(D):
    dm = D['main']; ds = load_extra('sweep', with_targets=False)
    ref = json.load(open(os.path.join(RES, 'ref_lyap_sweep.json')))
    keep = np.array([LIB['systems'][n]['family'] != 'RosslerRing' for n in dm['name']])
    P, _ = fit_predict(dm['F'][keep], dm['Y'][keep], ds['F'], seed=0)
    sc, _ = oof_scales(dm['F'][keep], dm['Y'][keep], dm['name'][keep], dm['noise'][keep], seed=0, max_iter=60, lr=0.2)
    W = weights_for(ds['noise'], sc)
    Q, piece = project(P, W, return_piece=True)
    # Eckmann spectrum of each record (number of positive exponents and their sum), for comparison
    import nolds
    from evidence import choose_tau
    eck = np.full((len(ds['name']), 3), np.nan)
    for i in range(len(ds['name'])):
        x = ds['raw'][i, :ds['N'][i]].astype(float); tau = choose_tau(x)
        try:
            sp = np.asarray(nolds.lyap_e(x, emb_dim=10, matrix_dim=4, min_tsep=2 * tau, tau=1))
            sp = np.sort(sp)[::-1]
            eck[i] = [sp[0], np.clip(sp, 0, None).sum(), np.sum(sp > 0)]
        except Exception:
            pass
    np.savez(os.path.join(RES, 'ext_sweep.npz'), raw=P, proj=Q, W=W, piece=piece, eck=eck, name=ds['name'], N=ds['N'], noise=ds['noise'], obs=ds['obs'])
    print('sweep done', np.bincount(piece), flush=True)


# ------------------------------------------------------------------------------------------ measured
def part_measured(D):
    dm = D['main']; dx = load_extra('measured', with_targets=False); dl = load_extra('lowrate')
    kz = np.load(os.path.join(ROOT, 'data', 'kantz_measured.npz'))['S'].astype(np.float64)
    is_laser = dx['name'] == 'laser'
    # noise level of each measured record from the Gaussian-kernel fit (Diks), used only to select the weights
    _, sig = CL.diks_fit(dx['gk_logT'].astype(np.float64), dx['npairs'].astype(np.float64))
    sig_rel = sig / np.sqrt(np.clip(1 - sig ** 2, 1e-3, None))
    nz_est = np.array(NOISES)[np.argmin(np.abs(np.array(NOISES)[None, :] - sig_rel[:, None]), 1)]
    out = dict(sigma_est=sig_rel, noise_cell=nz_est)
    for tag, F, Y, nm, nz, rows in (('main', dm['F'], dm['Y'], dm['name'], dm['noise'], ~is_laser),
                                    ('ext', np.vstack([dm['F'], dl['F']]), np.vstack([dm['Y'], dl['Y']]), np.concatenate([dm['name'], dl['name']]),
                                     np.concatenate([dm['noise'], dl['noise']]), is_laser)):
        P, _ = fit_predict(F, Y, dx['F'][rows], seed=0)
        sc, _ = oof_scales(F, Y, nm, nz, seed=0, max_iter=60, lr=0.2)
        W = weights_for(nz_est[rows], sc)
        Q, piece = project(P, W, return_piece=True)
        for k, v in (('raw', P), ('proj', Q), ('W', W)):
            out.setdefault(k, np.full((len(dx['name']), 4), np.nan))[rows] = v
        out.setdefault('piece', np.zeros(len(dx['name']), int))[rows] = piece
    # classical estimators with settings selected on the library at the same length, estimated noise level and sampling rate
    cand_x = dict(gp=CL.gp_grid(dx['slope'].astype(np.float64))[0], takens=CL.takens_grid(dx['takens'].astype(np.float64))[0],
                  ros=CL.rosenstein_grid(dx['div'].astype(np.float64))[0], kantz=CL.kantz_grid(kz)[0])
    lib_sets = {'main': dm, 'lowrate': dl}
    kz_lib = {s: np.load(os.path.join(ROOT, 'data', f'kantz_{s}.npz'))['S'].astype(np.float64) for s in lib_sets}
    cand_l = {s: dict(gp=CL.gp_grid(lib_sets[s]['slope'].astype(np.float64))[0], takens=CL.takens_grid(lib_sets[s]['takens'].astype(np.float64))[0],
                      ros=CL.rosenstein_grid(lib_sets[s]['div'].astype(np.float64))[0], kantz=CL.kantz_grid(kz_lib[s])[0]) for s in lib_sets}
    spec = {'Tuned GP': ('gp', 0, None), 'Tuned Takens ML': ('takens', 0, None), 'Tuned GP (D_KY)': ('gp', 1, None),
            'Tuned Rosenstein': ('ros', 2, loglam), 'Tuned Kantz': ('kantz', 2, loglam), 'Tuned Rosenstein (h)': ('ros', 3, loglam)}
    cx = cell_of(nz_est, dx['N'])
    for m, (key, col, tf) in spec.items():
        v = np.full(len(dx['name']), np.nan)
        for s, rows in (('main', ~is_laser), ('lowrate', is_laser)):
            L = lib_sets[s]
            p, _ = tuned(cand_l[s][key], L['Y'][:, col], np.ones(len(L['name']), bool), cell_of(L['noise'], L['N']), cand_x[key][rows], cx[rows], tf)
            v[rows] = p
        out[f'cls|{m}'] = v
    np.savez(os.path.join(RES, 'ext_measured.npz'), name=dx['name'], N=dx['N'], ppp=dx['ppp'], **out)
    print('measured done', flush=True)


if __name__ == '__main__':
    D = load_sets()
    for part in sys.argv[1:]:
        t0 = time.time()
        dict(factorial=part_factorial, nested=part_nested, lowrate=part_lowrate, sweep=part_sweep, measured=part_measured, colorext=part_colorext)[part](D)
        print('PART', part, 'done', round(time.time() - t0), flush=True)
