"""KAPPA - full experiment driver.  python run_all_kappa_experiments.py <part> [...]

parts:
  kappa       KAPPA (GBM heads + weighted consistency projection), 3 repeats of stratified 5-fold
              leave-systems-out, OOF on main + stress sets of held-out systems; full-library fit for MG
  classical   tuned/unsupervised classical estimators from the shared evidence (all windows)
  heavy       tuning + OOF for nolds/skdim estimators (subset, from classical_heavy.py output)
  ablation    evidence-group, learner and consistency-layer ablations (repeat 0)
  curve       library-size learning curve (repeat 0)
  lco         leave-cluster-out protocol
  analysis    informative-scale maps, grouped permutation importance, runtime
All outputs go to results/*.npz|json; collect_results.py builds experiment_data.json.
"""
import numpy as np, os, sys, json, time, warnings
warnings.filterwarnings('ignore')
from protocol import ROOT, load_library, targets, stratified_system_folds, cluster_folds
from kappa_model import fit_predict, oof_scales, weights_for, project, violations, gbm
import classical as CL
from evidence import compact_columns, EDGES, M_LIST
COLS, GROUPS = compact_columns()

RES = os.path.join(ROOT, 'results')
LIB = load_library()
SETS = ['main', 'length', 'noise30', 'rate', 'mg', 'color']
NOISES = (0.0, 0.05, 0.10, 0.20)


def load_sets():
    D = {}
    for s in SETS:
        Z = np.load(os.path.join(ROOT, 'data', f'windows_{s}.npz'), allow_pickle=True)
        D[s] = {k: Z[k] for k in Z.files if k != 'raw'}
        D[s]['F'] = np.nan_to_num(D[s]['F'][:, COLS].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        D[s]['Y'] = targets(D[s]['name'], D[s]['ppp'], LIB)
    return D


def cell_of(noise, N):
    nz = np.array(NOISES)[np.argmin(np.abs(np.array(NOISES)[None, :] - np.asarray(noise)[:, None]), 1)]
    Nn = np.where(np.asarray(N) <= 1414, 1000, 2000)
    return np.array([f'{a:.2f}_{b}' for a, b in zip(nz, Nn)])


def eval_index(D, fold, f):
    """Rows of every set whose system is held out in fold f (MG only for the full-library fit)."""
    ev = {}
    for s in SETS:
        if s == 'mg':
            if f == 'all':
                ev[s] = np.arange(len(D[s]['name']))
        elif f != 'all':
            fs = np.array([fold.get(n, -1) for n in D[s]['name']])
            ev[s] = np.where(fs == f)[0]
    return ev


# ------------------------------------------------------------------------------------------ KAPPA
def phys_columns():
    G = GROUPS
    names = ['corr_logC', 'corr_slope', 'takens', 'takens_nan', 'gk_logT', 'gk_slope', 'div', 'div_fit']
    return np.concatenate([np.arange(*G[g]) for g in names])


def part_kappa(D, repeats=(0, 1, 2), fold_fn=stratified_system_folds, tag='', cols=None):
    if cols is not None:                       # evidence subset (e.g. physics channels only)
        D = {s: dict(D[s], F=D[s]['F'][:, cols]) for s in D}
    Fm, Ym, nm, noise = D['main']['F'], D['main']['Y'], D['main']['name'], D['main']['noise']
    out = {}
    for r in repeats:
        fold = fold_fn(LIB, seed=r)
        fm = np.array([fold[n] for n in nm])
        raw = {s: np.full((len(D[s]['name']), 4), np.nan) for s in SETS}
        W = {s: np.full((len(D[s]['name']), 4), np.nan) for s in SETS}
        t0 = time.time()
        folds = list(range(5)) + (['all'] if r == 0 else [])
        for f in folds:
            tr = (fm != f) if f != 'all' else np.ones(len(fm), bool)
            ev = eval_index(D, fold, f)
            Fev = np.vstack([D[s]['F'][ev[s]] for s in ev])
            P, _ = fit_predict(Fm[tr], Ym[tr], Fev, seed=r)
            sc, _ = oof_scales(Fm[tr], Ym[tr], nm[tr], noise[tr], seed=r, max_iter=60, lr=0.2)
            c = 0
            for s in ev:
                k = len(ev[s]); raw[s][ev[s]] = P[c:c + k]; W[s][ev[s]] = weights_for(D[s]['noise'][ev[s]], sc); c += k
            print(f'kappa{tag} r{r} fold {f} {round(time.time() - t0)}s', flush=True)
        proj = {s: raw[s].copy() for s in SETS}
        for s in SETS:
            ok = np.isfinite(raw[s]).all(1)
            proj[s][ok] = project(raw[s][ok], W[s][ok])
        out[r] = dict(raw=raw, proj=proj, W=W)
        np.savez(os.path.join(RES, f'pred_kappa{tag}_r{r}.npz'), **{f'{k}_{s}': out[r][k][s] for k in ('raw', 'proj', 'W') for s in SETS})
    return out


# -------------------------------------------------------------------------------------- classical
def classical_candidates(D):
    C = {}
    for s in SETS:
        d = D[s]
        gp, gp_meta = CL.gp_grid(d['slope'].astype(np.float64))
        tk, tk_meta = CL.takens_grid(d['takens'].astype(np.float64))
        dk, sig = CL.diks_fit(d['gk_logT'].astype(np.float64), d['npairs'].astype(np.float64))
        pl = CL.gp_plateau(d['slope'].astype(np.float64), d['logC'].astype(np.float64), d['npairs'].astype(np.float64))
        ro, ro_meta = CL.rosenstein_grid(d['div'].astype(np.float64))
        kz, kz_meta = CL.kantz_grid(np.load(os.path.join(ROOT, 'data', f'kantz_{s}.npz'))['S'].astype(np.float64))
        C[s] = dict(gp=gp, takens=tk, diks=dk, diks_sigma=sig, plateau=pl, ros=ro, kantz=kz)
        print('candidates', s, gp.shape, tk.shape, round(float(np.nanmean(dk)), 3), flush=True)
    return C, dict(gp=gp_meta, takens=tk_meta, ros=ro_meta, kantz=kz_meta)


def tuned(Cmain, Ymain, train, cells_main, Cev, cells_ev, transform=None, recal=False):
    """Select a candidate column per (noise, length) cell on training rows; apply to eval rows.
    recal=True additionally maps the selected estimate through a linear correction a + b * estimate fitted on
    the training rows of the cell (a finite-sample bias correction calibrated on the training systems)."""
    y = Ymain
    pred = np.full(len(cells_ev), np.nan); chosen = {}; coef = {}
    for c in np.unique(cells_main):
        m = train & (cells_main == c)
        cand = Cmain[m]
        if transform is not None:
            cand = transform(cand)
        err = np.abs(cand - y[m][:, None]); err = np.where(np.isfinite(err), err, 10.0)
        chosen[c] = int(np.argmin(err.mean(0)))
        if recal:
            v, t = cand[:, chosen[c]], y[m]
            ok = np.isfinite(v) & np.isfinite(t)
            A = np.stack([np.ones(ok.sum()), v[ok]], 1)
            coef[c] = np.linalg.lstsq(A, t[ok], rcond=None)[0]
    for c in np.unique(cells_ev):
        k = chosen[c]
        m = cells_ev == c
        v = Cev[m, k]
        v = transform(v) if transform is not None else v
        pred[m] = coef[c][0] + coef[c][1] * v if recal else v
    return pred, chosen


def part_classical(D, fold_fn=stratified_system_folds, tag='', seed=0):
    C, meta = classical_candidates(D)
    fold = fold_fn(LIB, seed=seed)
    fm = np.array([fold[n] for n in D['main']['name']])
    cm = cell_of(D['main']['noise'], D['main']['N'])
    Ym = D['main']['Y']
    loglam = lambda v: np.log(np.clip(v, 1e-4, None))
    methods = {  # name: (candidate key, target column, transform[, recalibration])
        'GP-tuned': ('gp', 0, None), 'Takens-tuned': ('takens', 0, None), 'Diks-tuned': ('diks', 0, None),
        'GP-tuned(DKY)': ('gp', 1, None), 'Takens-tuned(DKY)': ('takens', 1, None),
        'Rosenstein-tuned': ('ros', 2, loglam), 'Rosenstein-tuned(h)': ('ros', 3, loglam),
        'Kantz-tuned': ('kantz', 2, loglam), 'Kantz-tuned(h)': ('kantz', 3, loglam),
        'GP-tuned+recal': ('gp', 0, None, True), 'Takens-tuned+recal': ('takens', 0, None, True),
        'GP-tuned+recal(DKY)': ('gp', 1, None, True), 'Takens-tuned+recal(DKY)': ('takens', 1, None, True)}
    out = {s: {} for s in SETS}
    chosen_log = {}
    for name, spec in methods.items():
        key, col, tf = spec[:3]; rc = len(spec) > 3
        for s in SETS:
            out[s][name] = np.full(len(D[s]['name']), np.nan)
        for f in list(range(5)) + ['all']:
            tr = (fm != f) if f != 'all' else np.ones(len(fm), bool)
            ev = eval_index(D, fold, f)
            for s in ev:
                ce = cell_of(D[s]['noise'][ev[s]], D[s]['N'][ev[s]])
                p, ch = tuned(C['main'][key], Ym[:, col], tr, cm, C[s][key][ev[s]], ce, tf, recal=rc)
                out[s][name][ev[s]] = p
            if f == 0:
                chosen_log[name] = {c: str(meta[key][k]) if key in meta else int(k) for c, k in ch.items()}
    for s in SETS:
        out[s]['GP-plateau'] = C[s]['plateau']
        out[s]['Diks'] = C[s]['diks'][:, -1]
        out[s]['Diks-sigma'] = C[s]['diks_sigma']
    np.savez(os.path.join(RES, f'pred_classical{tag}.npz'), **{f'{m}|{s}': out[s][m] for s in SETS for m in out[s]})
    json.dump(chosen_log, open(os.path.join(RES, f'classical_chosen{tag}.json'), 'w'), indent=1)
    return out


def part_heavy(D):
    """Tune nolds/skdim settings per cell on training systems (subset windows)."""
    out = {}
    for s in ('main', 'mg'):
        fn = os.path.join(RES, f'heavy_{s}.npz')
        if not os.path.exists(fn):
            continue
        out[s] = dict(np.load(fn))
    H = out['main']
    idx = np.asarray(H['idx'], int)                        # rows of the main set evaluated by these estimators
    fold = stratified_system_folds(LIB, seed=0)
    nm = D['main']['name'][idx]
    fm = np.array([fold[n] for n in nm])
    cm = cell_of(D['main']['noise'][idx], D['main']['N'][idx])
    Y = D['main']['Y'][idx]
    groups = {'GP (nolds)': ([f'gp_m{m}' for m in (4, 6, 8)], 0, None),
              'TwoNN': ([f'twonn_m{m}' for m in (4, 6, 8)], 0, None),
              'MLE (Levina-Bickel)': ([f'mle_m{m}' for m in (4, 6, 8)], 0, None),
              'CorrInt': ([f'corrint_m{m}' for m in (4, 6, 8)], 0, None),
              'Rosenstein (nolds)': ([f'ros_m{m}' for m in (4, 6, 8)], 2, lambda v: np.log(np.clip(v, 1e-4, None))),
              'Eckmann': ([f'eck_l1_{e}' for e in (7, 10, 13)], 2, lambda v: np.log(np.clip(v, 1e-4, None))),
              'Eckmann(h)': ([f'eck_h_{e}' for e in (7, 10, 13)], 3, lambda v: np.log(np.clip(v, 1e-4, None))),
              'Eckmann-KY': ([f'eck_ky_{e}' for e in (7, 10, 13)], 1, None),
              'GP (nolds,DKY)': ([f'gp_m{m}' for m in (4, 6, 8)], 1, None)}
    res = {'main': {}, 'mg': {}}
    for g, (keys, col, tf) in groups.items():
        Cand = np.stack([H[k] for k in keys], 1)
        pred = np.full(len(idx), np.nan)
        for f in range(5):
            p, _ = tuned(Cand, Y[:, col], fm != f, cm, Cand[fm == f], cm[fm == f], tf)
            pred[fm == f] = p
        res['main'][g] = pred
        if 'mg' in out:
            M = out['mg']; Cmg = np.stack([M[k] for k in keys], 1)
            cmg = cell_of(D['mg']['noise'][M['idx']], D['mg']['N'][M['idx']])
            p, _ = tuned(Cand, Y[:, col], np.ones(len(idx), bool), cm, Cmg, cmg, tf)
            res['mg'][g] = p
        # untuned defaults (m = 6, Eckmann (7,3)) for reference
    res['main']['GP (nolds, m=6, untuned)'] = H['gp_m6']
    res['main']['Rosenstein (nolds, m=6, untuned)'] = np.log(np.clip(H['ros_m6'], 1e-4, None))
    times = {k: float(np.nanmean(H[k])) for k in H if k.startswith('t_')}
    np.savez(os.path.join(RES, 'pred_heavy.npz'), idx_main=idx, idx_mg=out['mg']['idx'] if 'mg' in out else np.array([]),
             **{f'{g}|{s}': res[s][g] for s in res for g in res[s]})
    json.dump(times, open(os.path.join(RES, 'heavy_times.json'), 'w'), indent=1)


# ----------------------------------------------------------------------- noise-range augmentation
def part_noiseaug(D):
    """Library extended to sigma = 0.30 (noise30 windows of the training systems only); test on the
    sigma = 0.30 windows of the held-out systems. Classical estimators are re-tuned with the extra cells."""
    fold = stratified_system_folds(LIB, seed=0)
    dm, dn = D['main'], D['noise30']
    fm = np.array([fold[n] for n in dm['name']]); fn = np.array([fold[n] for n in dn['name']])
    F = np.vstack([dm['F'], dn['F']]); Y = np.vstack([dm['Y'], dn['Y']]); nm = np.concatenate([dm['name'], dn['name']])
    nz = np.concatenate([dm['noise'], dn['noise']]); ff = np.concatenate([fm, fn])
    is_n = np.r_[np.zeros(len(fm), bool), np.ones(len(fn), bool)]
    raw = np.full((len(fn), 4), np.nan); W = np.full((len(fn), 4), np.nan)
    Cs = {}
    for s in ('main', 'noise30'):
        gp, _ = CL.gp_grid(D[s]['slope'].astype(np.float64)); tk, _ = CL.takens_grid(D[s]['takens'].astype(np.float64))
        ro, _ = CL.rosenstein_grid(D[s]['div'].astype(np.float64))
        Cs[s] = dict(gp=gp, takens=tk, ros=ro)
    C = {k: np.vstack([Cs['main'][k], Cs['noise30'][k]]) for k in Cs['main']}
    cells = np.array([f'{a:.2f}_{1000 if b <= 1414 else 2000}' for a, b in zip(nz, np.concatenate([dm['N'], dn['N']]))])
    loglam = lambda v: np.log(np.clip(v, 1e-4, None))
    meths = {'GP-tuned': ('gp', 0, None), 'Takens-tuned': ('takens', 0, None), 'GP-tuned(DKY)': ('gp', 1, None),
             'Takens-tuned(DKY)': ('takens', 1, None), 'Rosenstein-tuned': ('ros', 2, loglam), 'Rosenstein-tuned(h)': ('ros', 3, loglam)}
    cls = {m: np.full(len(fn), np.nan) for m in meths}
    t0 = time.time()
    for f in range(5):
        tr = ff != f; te = is_n & (ff == f); te_n = fn == f
        P, _ = fit_predict(F[tr], Y[tr], F[te], seed=0)
        sc, _ = oof_scales(F[tr], Y[tr], nm[tr], nz[tr], seed=0, max_iter=60, lr=0.2)
        raw[te_n] = P; W[te_n] = weights_for(nz[te], sc)
        for m, (key, col, tf) in meths.items():
            p, _ = tuned(C[key], Y[:, col], tr, cells, C[key][te], cells[te], tf)
            cls[m][te_n] = p
        print('noiseaug fold', f, round(time.time() - t0), flush=True)
    proj = project(raw, W)
    np.savez(os.path.join(RES, 'pred_noiseaug.npz'), raw=raw, proj=proj, W=W, **{f'cls|{m}': v for m, v in cls.items()})


# --------------------------------------------------------------------------------------- ablation
def part_ablation(D):
    Fm, Ym, nm, noise = D['main']['F'], D['main']['Y'], D['main']['name'], D['main']['noise']
    fold = stratified_system_folds(LIB, seed=0)
    fm = np.array([fold[n] for n in nm])
    G = GROUPS
    sel = lambda names: np.concatenate([np.arange(*G[g]) for g in names])
    dim_ev = ['corr_logC', 'corr_slope', 'takens', 'takens_nan', 'gk_logT', 'gk_slope']
    dyn_ev = ['div', 'div_fit']
    gen_ev = ['ordinal', 'spectral', 'acf_tau', 'acf_abs', 'global']
    variants = {
        'GP curves only': sel(['corr_logC', 'corr_slope']),
        'dimension evidence': sel(dim_ev),
        'dimension + divergence': sel(dim_ev + dyn_ev),
        'w/o divergence': sel(dim_ev + gen_ev),
        'w/o dimension evidence': sel(dyn_ev + gen_ev),
        'generic statistics only': sel(gen_ev),
    }
    out = {}
    for vname, cols in variants.items():
        P = np.zeros_like(Ym)
        for f in range(5):
            tr, te = fm != f, fm == f
            P[te], _ = fit_predict(Fm[tr][:, cols], Ym[tr], Fm[te][:, cols], seed=0)
        out[vname] = P
        np.savez(os.path.join(RES, 'pred_ablation.npz'), **out)          # incremental save
        print('ablation', vname, np.round(np.nanmean(np.abs(P - Ym), 0), 3), flush=True)
    # learners on all evidence
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.neural_network import MLPRegressor
    for lname in ('Ridge', 'MLP', 'GBM (squared loss)'):
        P = np.zeros_like(Ym)
        for f in range(5):
            tr, te = fm != f, fm == f
            if lname == 'GBM (squared loss)':
                P[te], _ = fit_predict(Fm[tr], Ym[tr], Fm[te], seed=0, loss='squared_error')
                continue
            qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', random_state=0).fit(Fm[tr])
            Xtr, Xte = qt.transform(Fm[tr]), qt.transform(Fm[te])
            ym, ys = np.nanmean(Ym[tr], 0), np.nanstd(Ym[tr], 0)
            for k in range(4):
                ok = np.isfinite(Ym[tr][:, k])
                yt = (Ym[tr][ok, k] - ym[k]) / ys[k]
                if lname == 'Ridge':
                    mdl = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Xtr[ok], yt)
                    P[te, k] = mdl.predict(Xte) * ys[k] + ym[k]
                else:
                    preds = []
                    for sd in range(3):
                        mdl = MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-2, learning_rate_init=1e-3, max_iter=200,
                                           early_stopping=True, random_state=sd).fit(Xtr[ok], yt)
                        preds.append(mdl.predict(Xte))
                    P[te, k] = np.mean(preds, 0) * ys[k] + ym[k]
        out[lname] = P
        np.savez(os.path.join(RES, 'pred_ablation.npz'), **out)
        print('learner', lname, np.round(np.nanmean(np.abs(P - Ym), 0), 3), flush=True)
    np.savez(os.path.join(RES, 'pred_ablation.npz'), **out)


# -------------------------------------------------------------------------------- learning curve
def part_curve(D, sizes=(8, 16, 32, 48, 64), reps=3):
    Fm, Ym, nm = D['main']['F'], D['main']['Y'], D['main']['name']
    fold = stratified_system_folds(LIB, seed=0)
    fm = np.array([fold[n] for n in nm])
    gp, _ = CL.gp_grid(D['main']['slope'].astype(np.float64))
    cm = cell_of(D['main']['noise'], D['main']['N'])
    res = []
    for f in range(5):
        te = fm == f
        tr_sys = sorted(set(nm[fm != f]))
        for size in list(sizes) + [len(tr_sys)]:
            for rep in range(reps if size < len(tr_sys) else 1):
                rng = np.random.default_rng(100 * f + rep)
                pick = set(rng.choice(tr_sys, min(size, len(tr_sys)), replace=False))
                tr = np.array([n in pick for n in nm])
                P, _ = fit_predict(Fm[tr], Ym[tr][:, :2], Fm[te], seed=rep)
                g0, _ = tuned(gp, Ym[:, 0], tr, cm, gp[te], cm[te])
                g1, _ = tuned(gp, Ym[:, 1], tr, cm, gp[te], cm[te])
                res.append(dict(fold=f, size=size if size < len(tr_sys) else -1, n_sys=len(pick), rep=rep,
                                kappa_d2=float(np.nanmean(np.abs(P[:, 0] - Ym[te, 0]))), kappa_dky=float(np.nanmean(np.abs(P[:, 1] - Ym[te, 1]))),
                                gp_d2=float(np.nanmean(np.abs(g0 - Ym[te, 0]))), gp_dky=float(np.nanmean(np.abs(g1 - Ym[te, 1])))))
                print('curve', res[-1], flush=True)
    json.dump(res, open(os.path.join(RES, 'learning_curve.json'), 'w'), indent=1)


# ------------------------------------------------------------------------------------- analysis
def part_analysis(D):
    from scipy.stats import spearmanr
    d = D['main']; Y = d['Y']
    out = {}
    # informative-scale maps: across-system rank correlation between the local slope at (m, r) and D2
    maps = {}
    for nz in NOISES:
        m = (d['noise'] == nz) & (d['N'] == 2000) & np.isfinite(Y[:, 0])
        S = d['slope'][m].astype(np.float64)
        R = np.zeros((S.shape[1], S.shape[2]))
        MAE = np.zeros_like(R)
        for i in range(S.shape[1]):
            for j in range(S.shape[2]):
                v = S[:, i, j]
                R[i, j] = spearmanr(v, Y[m, 0]).correlation if np.std(v) > 1e-9 else 0.0
                MAE[i, j] = np.mean(np.abs(v - Y[m, 0]))
        maps[f'{nz:.2f}'] = dict(spearman=np.nan_to_num(R).tolist(), mae=MAE.tolist())
    out['scale_maps'] = maps
    out['edges'] = EDGES.tolist(); out['m_list'] = list(M_LIST)
    # grouped permutation importance of the D2 and D_KY heads (fold 0 of repeat 0)
    fold = stratified_system_folds(LIB, seed=0)
    fm = np.array([fold[n] for n in d['name']])
    G = GROUPS
    imp = {}
    for f in range(5):
        tr, te = fm != f, fm == f
        _, models = fit_predict(d['F'][tr], Y[tr], d['F'][te][:5], seed=0)
        rng = np.random.default_rng(f)
        base = [np.nanmean(np.abs(models[k].predict(d['F'][te]) - Y[te, k])) for k in range(4)]
        for g, (a, b) in G.items():
            Xp = d['F'][te].copy()
            perm = rng.permutation(Xp.shape[0])
            Xp[:, a:b] = Xp[perm, a:b]
            for k in range(4):
                imp.setdefault(g, np.zeros(4))
                imp[g][k] += (np.nanmean(np.abs(models[k].predict(Xp) - Y[te, k])) - base[k]) / 5
        print('importance fold', f, flush=True)
    out['group_importance'] = {g: v.tolist() for g, v in imp.items()}
    # runtime
    t0 = time.time(); _, models = fit_predict(d['F'][:2000], Y[:2000], d['F'][:10], seed=0)
    t1 = time.time()
    for _ in range(3):
        for mdl in models:
            mdl.predict(d['F'][:1000])
    out['runtime'] = dict(evidence_N1000=float(np.median(d['secs'][d['N'] == 1000])), evidence_N2000=float(np.median(d['secs'][d['N'] == 2000])),
                          heads_per_window=float((time.time() - t1) / 3000))
    json.dump(out, open(os.path.join(RES, 'analysis.json'), 'w'))


if __name__ == '__main__':
    D = load_sets()
    for part in sys.argv[1:]:
        t0 = time.time()
        if part == 'kappa':
            part_kappa(D)
        elif part == 'kappa0':
            part_kappa(D, repeats=(0,))
        elif part == 'classical':
            part_classical(D)
        elif part == 'heavy':
            part_heavy(D)
        elif part == 'ablation':
            part_ablation(D)
        elif part == 'curve':
            part_curve(D)
        elif part == 'lco':
            part_kappa(D, repeats=(0,), fold_fn=cluster_folds, tag='_lco')
            part_classical(D, fold_fn=cluster_folds, tag='_lco')
        elif part == 'analysis':
            part_analysis(D)
        elif part == 'noiseaug':
            part_noiseaug(D)
        elif part == 'phys':
            if os.environ.get('KAPPA_SEEDS', '3') != '3':      # reference model trained with the same number of tree models
                part_kappa(D, repeats=(0,), tag='_ref')
            part_kappa(D, repeats=(0,), tag='_phys', cols=phys_columns())
        print('PART', part, 'done', round(time.time() - t0), flush=True)
