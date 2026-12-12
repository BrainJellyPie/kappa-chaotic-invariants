"""Collect every prediction file into results/experiment_data.json and summary_tables.txt."""
import numpy as np, json, os
from protocol import ROOT, load_library, targets, stratified_system_folds, metrics, system_mae, paired_system_test
from kappa_model import violations, project, in_piece, P_MAX

RES = os.path.join(ROOT, 'results')
LIB = load_library()
SETS = ['main', 'length', 'noise30', 'rate', 'mg', 'color']
TN = ['d2', 'dky', 'loglam', 'logh']


def load_sets():
    D = {}
    for s in SETS:
        Z = np.load(os.path.join(ROOT, 'data', f'windows_{s}.npz'), allow_pickle=True)
        D[s] = {k: Z[k] for k in ('name', 'noise', 'N', 'ppp', 'traj', 'obs', 'secs', 'kind')}
        D[s]['Y'] = targets(D[s]['name'], D[s]['ppp'], LIB)
    return D


def boot_ci(err, names, n_boot=2000, seed=0):
    """95% CI of the window-averaged MAE, resampling systems."""
    sysn = np.unique(names)
    per = {n: err[names == n] for n in sysn}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(sysn, len(sysn), replace=True)
        e = np.concatenate([per[n] for n in pick])
        vals.append(e.mean())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def method_table(D, preds, k, s='main', rows=None, ci=True):
    """preds: dict method -> (n,) prediction for target k on set s (NaN = not evaluated)."""
    d = D[s]; y = d['Y'][:, k]
    out = {}
    for m, p in preds.items():
        ok = (np.isfinite(p) & np.isfinite(y)) if rows is None else (np.isfinite(p) & np.isfinite(y) & rows)
        if ok.sum() == 0:
            continue
        r = metrics(p[ok], y[ok])
        if ci:
            r['ci'] = boot_ci(np.abs(p[ok] - y[ok]), d['name'][ok])
        r['by_noise'] = {f'{nz:.2f}': float(np.mean(np.abs(p[ok & (d['noise'] == nz)] - y[ok & (d['noise'] == nz)])))
                         for nz in np.unique(d['noise'][ok])}
        r['by_N'] = {int(N): float(np.mean(np.abs(p[ok & (d['N'] == N)] - y[ok & (d['N'] == N)]))) for N in np.unique(d['N'][ok])}
        r['by_ppp'] = {int(q): float(np.mean(np.abs(p[ok & (d['ppp'] == q)] - y[ok & (d['ppp'] == q)]))) for q in np.unique(d['ppp'][ok])}
        r['by_N_noise'] = {f'{int(N)}|{nz:.2f}': float(np.mean(np.abs(p[sel] - y[sel])))
                           for N in np.unique(d['N'][ok]) for nz in np.unique(d['noise'][ok])
                           for sel in [ok & (d['N'] == N) & (d['noise'] == nz)] if sel.any()}
        bins = [0, 2.2, 2.6, 3.2, 4.5, 99] if k < 2 else None
        if bins is not None:
            yb = d['Y'][:, k]
            r['by_dim'] = {f'{bins[i]}-{bins[i + 1]}': float(np.mean(np.abs(p[sel] - y[sel])))
                           for i in range(len(bins) - 1) for sel in [ok & (yb >= bins[i]) & (yb < bins[i + 1])] if sel.any()}
            r['bias_by_dim'] = {f'{bins[i]}-{bins[i + 1]}': float(np.mean(p[sel] - y[sel]))
                                for i in range(len(bins) - 1) for sel in [ok & (yb >= bins[i]) & (yb < bins[i + 1])] if sel.any()}
        r['sys_mae'] = system_mae(p[ok], y[ok], d['name'][ok])
        out[m] = r
    return out


def main():
    D = load_sets()
    E = {'targets': TN}
    # ------------------------------------------------------------------ library / check
    check = json.load(open(os.path.join(RES, 'reference_check.json')))
    E['check'] = {n: {k: a.get(k) for k in ('d2', 'dky', 'catalogue_d2', 'catalogue_dky', 'reasons', 'family', 'lam1_per_period', 'dim',
                                            'd2_traj_sd', 'd2_ok', 'd2_note', 'plateau_sd', 'small_scale_gap')}
                  for n, a in check.items() if not a.get('external')}
    E['library'] = {n: {k: s[k] for k in ('d2', 'd2_ok', 'dky', 'lam1', 'h', 'period', 'family', 'cluster', 'd2_sd', 'dky_sd', 'dim')}
                    for n, s in LIB['systems'].items()}
    E['external'] = {n: {k: s[k] for k in ('d2', 'd2_raw', 'dky', 'lam1', 'h', 'period', 'tau', 'd2_sd')} for n, s in LIB['external'].items()}
    E['counts'] = {s: int(len(D[s]['name'])) for s in SETS}
    # ------------------------------------------------------------------ predictions
    K = {r: np.load(os.path.join(RES, f'pred_kappa_r{r}.npz')) for r in (0, 1, 2) if os.path.exists(os.path.join(RES, f'pred_kappa_r{r}.npz'))}
    C = np.load(os.path.join(RES, 'pred_classical.npz'))
    cls = {}
    for key in C.files:
        m, s = key.split('|'); cls.setdefault(s, {})[m] = C[key]
    ML = {}
    for m in ('minirocket', 'catch22', 'cnn'):
        fn = os.path.join(RES, f'pred_{m}_r0.npz')
        if os.path.exists(fn):
            ML[m] = np.load(fn)
    MLN = {'minirocket': 'MiniRocket + ridge', 'catch22': 'catch22 + GBM', 'cnn': 'InceptionTime-CNN'}
    H = np.load(os.path.join(RES, 'pred_heavy.npz')) if os.path.exists(os.path.join(RES, 'pred_heavy.npz')) else None

    def all_preds(s, k):
        P = {'KAPPA': K[0][f'proj_{s}'][:, k], 'KAPPA (raw heads)': K[0][f'raw_{s}'][:, k]}
        for m in ML:
            P[MLN[m]] = ML[m][s][:, k]
        n = len(D[s]['name'])
        if k == 0:
            for m in ('GP-tuned', 'Takens-tuned', 'Diks-tuned', 'GP-plateau', 'Diks', 'GP-tuned+recal', 'Takens-tuned+recal'):
                P[m] = cls[s][m]
        elif k == 1:
            P['GP-tuned (to D_KY)'] = cls[s]['GP-tuned(DKY)']; P['Takens-tuned (to D_KY)'] = cls[s]['Takens-tuned(DKY)']
            P['GP-tuned+recal (to D_KY)'] = cls[s]['GP-tuned+recal(DKY)']; P['Takens-tuned+recal (to D_KY)'] = cls[s]['Takens-tuned+recal(DKY)']
        elif k == 2:
            P['Rosenstein-tuned'] = cls[s]['Rosenstein-tuned']; P['Kantz-tuned'] = cls[s]['Kantz-tuned']
        elif k == 3:
            P['Rosenstein-tuned (to h)'] = cls[s]['Rosenstein-tuned(h)']; P['Kantz-tuned (to h)'] = cls[s]['Kantz-tuned(h)']
        if H is not None and s in ('main', 'mg'):
            idx = H['idx_main'] if s == 'main' else H['idx_mg']
            hk = {0: ['GP (nolds)', 'TwoNN', 'MLE (Levina-Bickel)', 'CorrInt'], 1: ['Eckmann-KY', 'GP (nolds,DKY)'],
                  2: ['Rosenstein (nolds)', 'Eckmann'], 3: ['Eckmann(h)']}[k]
            for m in hk:
                key = f'{m}|{s}'
                if key in H.files:
                    v = np.full(n, np.nan); v[idx] = H[key]; P[m] = v
        return P

    E['main'] = {}
    sub = np.zeros(len(D['main']['name']), bool)
    if H is not None:
        sub[H['idx_main']] = True
    for k, t in enumerate(TN):
        P = all_preds('main', k)
        ymean = np.full(len(D['main']['name']), np.nan)
        fold = stratified_system_folds(LIB, seed=0)
        fm = np.array([fold[n] for n in D['main']['name']])
        for f in range(5):
            ymean[fm == f] = np.nanmean(D['main']['Y'][fm != f, k])
        P['training mean'] = ymean
        full = {m: p for m, p in P.items() if np.isfinite(p).mean() > 0.99}
        E['main'][t] = dict(all=method_table(D, full, k), subset=method_table(D, P, k, rows=sub, ci=True))
        # paired system-level tests against KAPPA (all rows where both exist)
        ref = system_mae(P['KAPPA'], D['main']['Y'][:, k], D['main']['name'])
        tests = {}
        for m, p in P.items():
            if m == 'KAPPA':
                continue
            ok = np.isfinite(p)
            e_m = system_mae(p[ok], D['main']['Y'][ok, k], D['main']['name'][ok])
            e_k = system_mae(P['KAPPA'][ok], D['main']['Y'][ok, k], D['main']['name'][ok])
            tests[m] = paired_system_test(e_k, e_m)
        E['main'][t]['paired'] = tests
        E['main'][t]['repeats'] = {str(r): metrics(K[r]['proj_main'][:, k], D['main']['Y'][:, k]) for r in K}  # metrics masks NaN targets
        E['main'][t]['repeats_raw'] = {str(r): metrics(K[r]['raw_main'][:, k], D['main']['Y'][:, k]) for r in K}
    # ------------------------------------------------------------------ consistency
    Y = D['main']['Y']
    cons = {}
    for r in K:
        Rw, Pj, W = K[r]['raw_main'], K[r]['proj_main'], K[r]['W_main']
        dist2 = (W * (Rw - Pj) ** 2).sum(1)
        e_raw = (W * (Rw - Y) ** 2).sum(1); e_proj = (W * (Pj - Y) ** 2).sum(1)
        inC = np.isfinite(Y).all(1) & np.any([in_piece(Y, p) for p in range(1, P_MAX + 1)], 0)
        cons[str(r)] = dict(viol_raw=violations(Rw), viol_proj=violations(Pj), frac_projected=float(np.mean(dist2 > 1e-12)),
                            pythag_holds=float(np.mean((e_proj <= e_raw - dist2 + 1e-9)[inC])), truth_in_C=float(inC.mean()),
                            mae_raw=np.nanmean(np.abs(Rw - Y), 0).tolist(), mae_proj=np.nanmean(np.abs(Pj - Y), 0).tolist(),
                            mae_raw_moved=np.nanmean(np.abs(Rw - Y)[dist2 > 1e-12], 0).tolist(), mae_proj_moved=np.nanmean(np.abs(Pj - Y)[dist2 > 1e-12], 0).tolist(),
                            werr_raw=float(np.nanmean(e_raw[inC])), werr_proj=float(np.nanmean(e_proj[inC])))
    E['consistency'] = cons
    R0 = K[0]
    from kappa_model import project
    _, piece = project(R0['raw_main'], R0['W_main'], return_piece=True)
    fin = np.isfinite(Y).all(1)
    Yf = np.where(np.isfinite(Y), Y, 0.0)
    inC_any = fin & np.any([in_piece(Yf, p) for p in range(1, P_MAX + 1)], 0)
    in_sel = fin & np.array([in_piece(Yf[i:i + 1], int(piece[i]))[0] for i in range(len(Y))])
    cat = np.where(~inC_any, 2, np.where(in_sel, 0, 1))          # 0 selected piece, 1 other piece, 2 truth outside C
    Rw, Pj, W0 = R0['raw_main'], R0['proj_main'], R0['W_main']
    d2 = (W0 * (Rw - Pj) ** 2).sum(1); er = (W0 * (Rw - Y) ** 2).sum(1) - (W0 * (Pj - Y) ** 2).sum(1); mv = fin & (d2 > 1e-12)
    E['pythagoras'] = {str(c): dict(n=int((mv & (cat == c)).sum()), bound=float(np.mean(er[mv & (cat == c)] >= d2[mv & (cat == c)] - 1e-9)),
                                    reduced=float(np.mean(er[mv & (cat == c)] > 0))) for c in (0, 1, 2)}
    E['pythagoras']['all'] = dict(n=int(mv.sum()), bound=float(np.mean(er[mv] >= d2[mv] - 1e-9)), reduced=float(np.mean(er[mv] > 0)),
                                  frac_moved=float(np.mean(d2[fin] > 1e-12)))
    rng = np.random.default_rng(0); pick = rng.choice(np.where(fin)[0], 1500, replace=False)
    E['consistency_scatter'] = dict(raw=Rw[pick].tolist(), proj=Pj[pick].tolist(), y=Y[pick].tolist(), W=W0[pick].tolist(),
                                    noise=D['main']['noise'][pick].tolist(), cat=cat[pick].tolist(), d2=d2[pick].tolist(), er=er[pick].tolist())
    # violations of baseline combinations (independent estimators)
    vb = {}
    for m, P4 in {'MiniRocket + ridge': ML.get('minirocket'), 'InceptionTime-CNN': ML.get('cnn'), 'catch22 + GBM': ML.get('catch22')}.items():
        if P4 is not None:
            vb[m] = violations(P4['main'])
    cl4 = np.stack([cls['main']['GP-tuned'], cls['main']['GP-tuned(DKY)'], cls['main']['Rosenstein-tuned'], cls['main']['Rosenstein-tuned(h)']], 1)
    vb['GP-tuned + Rosenstein-tuned'] = violations(cl4)
    vb['KAPPA (raw heads)'] = violations(R0['raw_main']); vb['KAPPA'] = violations(R0['proj_main'])
    if H is not None:
        idx = H['idx_main']
        h4 = np.stack([H['GP (nolds)|main'], H['Eckmann-KY|main'], H['Eckmann|main'], H['Eckmann(h)|main']], 1)
        ok = np.isfinite(h4).all(1)
        vb['GP (nolds) + Eckmann'] = violations(h4[ok])
    E['violations'] = vb
    # ------------------------------------------------------------------ stress sets
    E['stress'] = {}
    for s in ('length', 'noise30', 'rate'):
        E['stress'][s] = {t: method_table(D, {m: p for m, p in all_preds(s, k).items() if np.isfinite(p).mean() > 0.99}, k, s=s, ci=False)
                          for k, t in enumerate(TN)}
    # in-distribution reference cells for the stress comparisons
    E['stress']['main_ref'] = {t: method_table(D, {m: p for m, p in all_preds('main', k).items() if np.isfinite(p).mean() > 0.99}, k, ci=False)
                               for k, t in enumerate(TN)}
    # ------------------------------------------------------------------ leave-cluster-out
    fn = os.path.join(RES, 'pred_kappa_lco_r0.npz')
    if os.path.exists(fn):
        KL = np.load(fn); CLc = np.load(os.path.join(RES, 'pred_classical_lco.npz'))
        lco = {}
        for k, t in enumerate(TN):
            P = {'KAPPA': KL['proj_main'][:, k], 'KAPPA (raw heads)': KL['raw_main'][:, k]}
            nm = {0: ['GP-tuned', 'Takens-tuned', 'Diks-tuned', 'GP-plateau'], 1: ['GP-tuned(DKY)', 'Takens-tuned(DKY)'],
                  2: ['Rosenstein-tuned'], 3: ['Rosenstein-tuned(h)']}[k]
            for m in nm:
                P[m] = CLc[f'{m}|main']
            lco[t] = method_table(D, P, k)
        E['lco'] = lco
    # ------------------------------------------------------------------ physics-evidence-only variant
    fn = os.path.join(RES, 'pred_kappa_phys_r0.npz')
    if os.path.exists(fn):
        KP = np.load(fn)
        fr = os.path.join(RES, 'pred_kappa_ref_r0.npz')       # reference model trained like the variant, if present
        KB = np.load(fr) if os.path.exists(fr) else K[0]
        E['kappa_ref_main'] = {t: float(np.nanmean(np.abs(KB['proj_main'][:, k] - Y[:, k]))) for k, t in enumerate(TN)}
        E['phys'] = {}
        for s_ in SETS:
            E['phys'][s_] = {}
            for k, t in enumerate(TN):
                y = D[s_]['Y'][:, k]
                a_, b_ = KB[f'proj_{s_}'][:, k], KP[f'proj_{s_}'][:, k]
                ok = np.isfinite(y) & np.isfinite(a_) & np.isfinite(b_)
                if ok.any():
                    E['phys'][s_][t] = dict(kappa=float(np.mean(np.abs(a_[ok] - y[ok]))), phys=float(np.mean(np.abs(b_[ok] - y[ok]))),
                                            kappa_rho=metrics(a_[ok], y[ok])['spearman'], phys_rho=metrics(b_[ok], y[ok])['spearman'])
        E['phys_mg'] = {t: {n: float(np.mean(KP['proj_mg'][(D['mg']['name'] == n) & (D['mg']['noise'] == 0.05), k])) for n in np.unique(D['mg']['name'])}
                        for k, t in enumerate(TN)}
    # ------------------------------------------------------------------ noise-range augmentation
    fn = os.path.join(RES, 'pred_noiseaug.npz')
    if os.path.exists(fn):
        NA = np.load(fn)
        nmap = {0: ['GP-tuned', 'Takens-tuned'], 1: ['GP-tuned(DKY)', 'Takens-tuned(DKY)'], 2: ['Rosenstein-tuned'], 3: ['Rosenstein-tuned(h)']}
        E['noiseaug'] = {t: method_table(D, {'KAPPA': NA['proj'][:, k], **{m: NA[f'cls|{m}'] for m in nmap[k]}}, k, s='noise30', ci=False)
                         for k, t in enumerate(TN)}
    # ------------------------------------------------------------------ Mackey-Glass
    mg = {}
    d = D['mg']
    for k, t in enumerate(TN):
        P = all_preds('mg', k)
        mg[t] = {}
        for m, p in P.items():
            if not np.isfinite(p).any():
                continue
            mg[t][m] = {}
            for n in np.unique(d['name']):
                for nz in np.unique(d['noise']):
                    sel = (d['name'] == n) & (d['noise'] == nz) & np.isfinite(p)
                    if sel.any():
                        mg[t][m][f'{n}|{nz:.2f}'] = [float(np.mean(p[sel])), float(np.std(p[sel])), float(np.nanmean(np.abs(p[sel] - d['Y'][sel, k])))]
    E['mg'] = mg
    # ------------------------------------------------------------------ ablation / curve / analysis
    fn = os.path.join(RES, 'pred_ablation.npz')
    if os.path.exists(fn):
        A = np.load(fn)
        ab = {v: {t: float(np.nanmean(np.abs(A[v][:, k] - Y[:, k]))) for k, t in enumerate(TN)} for v in A.files}
        fr = os.path.join(RES, 'pred_kappa_ref_r0.npz')       # baseline trained like the ablation variants, if present
        RB = np.load(fr) if os.path.exists(fr) else R0
        ab['KAPPA (all evidence, GBM, raw heads)'] = {t: float(np.nanmean(np.abs(RB['raw_main'][:, k] - Y[:, k]))) for k, t in enumerate(TN)}
        ab['KAPPA (all evidence, GBM, projected)'] = {t: float(np.nanmean(np.abs(RB['proj_main'][:, k] - Y[:, k]))) for k, t in enumerate(TN)}
        # consistency-layer variants
        Rw, W = RB['raw_main'], RB['W_main']
        clip = Rw.copy(); clip[:, 1] = np.maximum(clip[:, 1], 2.0); clip[:, 0] = np.minimum(clip[:, 0], clip[:, 1]); clip[:, 3] = np.maximum(clip[:, 3], clip[:, 2])
        from kappa_model import project
        unw = project(Rw, np.ones_like(W))
        ab['consistency: clipping'] = {t: float(np.nanmean(np.abs(clip[:, k] - Y[:, k]))) for k, t in enumerate(TN)}
        ab['consistency: unweighted projection'] = {t: float(np.nanmean(np.abs(unw[:, k] - Y[:, k]))) for k, t in enumerate(TN)}
        E['ablation'] = ab
    for nm in ('learning_curve', 'analysis'):
        fn = os.path.join(RES, f'{nm}.json')
        if os.path.exists(fn):
            E[nm] = json.load(open(fn))
    fn = os.path.join(RES, 'runtime_bench.json')
    if os.path.exists(fn):
        E['runtime_bench'] = json.load(open(fn))
    fn = os.path.join(RES, 'heavy_times.json')
    if os.path.exists(fn):
        E['heavy_times'] = json.load(open(fn))
    import collect_extended
    collect_extended.add(E, D, K, cls, ML, H, cat, piece)
    json.dump(E, open(os.path.join(RES, 'experiment_data.json'), 'w'), default=float)
    write_tables(E)


def write_tables(E):
    L = []
    for t in TN:
        L.append(f'=== main set, target {t}: all windows (OOF, held-out systems) ===')
        for m, r in sorted(E['main'][t]['all'].items(), key=lambda kv: kv[1]['mae']):
            L.append(f"  {m:34s} MAE {r['mae']:.4f} [{r['ci'][0]:.4f},{r['ci'][1]:.4f}]  medAE {r['medae']:.4f}  within10% {r['within']:.3f}  rho {r['spearman']:.3f}  "
                     + ' '.join(f'{k}:{v:.3f}' for k, v in r['by_noise'].items()))
        L.append(f'--- subset (heavy-baseline windows) ---')
        for m, r in sorted(E['main'][t]['subset'].items(), key=lambda kv: kv[1]['mae']):
            L.append(f"  {m:34s} MAE {r['mae']:.4f} [{r['ci'][0]:.4f},{r['ci'][1]:.4f}]  rho {r['spearman']:.3f}  valid {r['valid']:.3f} n {r['n']}")
        L.append('--- paired system-level tests (KAPPA - other; negative favours KAPPA) ---')
        for m, r in E['main'][t]['paired'].items():
            L.append(f"  vs {m:31s} diff {r['diff']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] p={r['p']:.2e} KAPPA better on {r['win']:.2f} of {r['n']} systems")
        L.append('--- repeats ---  ' + '  '.join(f"r{k}: {v['mae']:.4f}" for k, v in E['main'][t]['repeats'].items()))
    L.append('=== consistency ===')
    for r, c in E['consistency'].items():
        L.append(f"  repeat {r}: viol raw {c['viol_raw']}  viol proj {c['viol_proj']}  projected {c['frac_projected']:.3f}  pythag {c['pythag_holds']:.4f} truth_in_C {c['truth_in_C']:.4f}")
        L.append(f"     MAE raw {np.round(c['mae_raw'], 4)}  proj {np.round(c['mae_proj'], 4)}  (moved rows raw {np.round(c['mae_raw_moved'], 4)} proj {np.round(c['mae_proj_moved'], 4)})")
    L.append('=== violations of independent estimators ===')
    for m, v in E['violations'].items():
        L.append(f'  {m:34s} {v}')
    for s in ('length', 'noise30', 'rate'):
        for t in TN:
            L.append(f'=== stress {s} {t} ===')
            for m, r in sorted(E['stress'][s][t].items(), key=lambda kv: kv[1]['mae']):
                L.append(f"  {m:34s} MAE {r['mae']:.4f} by_N {r['by_N']} by_noise {r['by_noise']} by_ppp {r['by_ppp']}")
    if 'lco' in E:
        for t in TN:
            L.append(f'=== leave-cluster-out {t} ===')
            for m, r in sorted(E['lco'][t].items(), key=lambda kv: kv[1]['mae']):
                L.append(f"  {m:34s} MAE {r['mae']:.4f} [{r['ci'][0]:.4f},{r['ci'][1]:.4f}] rho {r['spearman']:.3f}")
    if 'ablation' in E:
        L.append('=== ablation (MAE per target) ===')
        for v, r in E['ablation'].items():
            L.append(f'  {v:42s} ' + '  '.join(f'{t}:{r[t]:.4f}' for t in TN))
    open(os.path.join(RES, 'summary_tables.txt'), 'w').write('\n'.join(L))
    print('\n'.join(L[:60]))


if __name__ == '__main__':
    main()
