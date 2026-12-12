"""Summaries of the further experiments, added to experiment_data.json by collect_results.py."""
import numpy as np, json, os
from scipy.stats import wilcoxon, spearmanr, binomtest
from protocol import ROOT, load_library, targets, stratified_system_folds, system_mae, metrics
from kappa_model import project, violations, in_piece, P_MAX

RES = os.path.join(ROOT, 'results')
LIB = load_library()
TN = ['d2', 'dky', 'loglam', 'logh']


def n_positive(lam):
    """Number of positive exponents after removing the exponent of the flow direction (smallest magnitude)."""
    lam = np.asarray(lam, float)
    return int(np.sum(np.delete(lam, np.argmin(np.abs(lam))) > 0))


def jload(fn):
    fn = os.path.join(RES, fn)
    return json.load(open(fn)) if os.path.exists(fn) else None


def add(E, D, K, cls, ML, H, cat, piece):
    d = D['main']; Y = d['Y']; names = d['name']
    R0 = K[0]; Rw, Pj, W = R0['raw_main'], R0['proj_main'], R0['W_main']
    fin = np.isfinite(Y).all(1)

    # ------------------------------------------------------------- worst-case bound of Proposition 3 (iii)
    Yf = np.where(np.isfinite(Y), Y, 0.0)
    PC = project(Yf, W)                                           # nearest admissible point to the reference
    distC = np.sqrt((W * (Yf - PC) ** 2).sum(1))
    e_raw = np.sqrt((W * (Rw - Yf) ** 2).sum(1)); e_proj = np.sqrt((W * (Pj - Yf) ** 2).sum(1))
    moved = fin & ((W * (Rw - Pj) ** 2).sum(1) > 1e-12)
    wc = {}
    for c in (0, 1, 2):
        m = moved & (cat == c)
        if m.any():
            ratio = e_proj[m] / np.maximum(e_raw[m], 1e-12)
            wc[str(c)] = dict(n=int(m.sum()), bound_iii=float(np.mean(e_proj[m] <= 2 * e_raw[m] + distC[m] + 1e-9)),
                              ratio_median=float(np.median(ratio)), ratio_p95=float(np.percentile(ratio, 95)), ratio_max=float(ratio.max()),
                              mae_raw=np.nanmean(np.abs(Rw[m] - Y[m]), 0).tolist(), mae_proj=np.nanmean(np.abs(Pj[m] - Y[m]), 0).tolist(),
                              systems=sorted(set(names[m].tolist())))
    E['worst_case'] = wc
    # tolerance table with the generalized relation
    E['tolerance'] = {f'{t:.2f}': violations(Rw, tol=max(t, 1e-9)) for t in (0.0, 0.05, 0.10)}
    # first-submission two-piece set against the generalized set
    two = project(Rw, W, mode='two')
    E['two_piece'] = dict(viol_two=violations(two), mae_two=np.nanmean(np.abs(two - Y), 0).tolist(),
                          mae_full=np.nanmean(np.abs(Pj - Y), 0).tolist(), frac_differ=float(np.nanmean(np.abs(two - Pj).max(1) > 1e-9)))

    # ------------------------------------------------------------- several positive exponents
    psys = {n: n_positive(LIB['systems'][n]['lam']) for n in LIB['systems']}
    E['n_positive'] = psys
    multi = np.array([psys[n] >= 2 for n in names])
    strat = {}
    CR = None
    for k, t in enumerate(TN):
        P = {m: p for m, p in CR_all_preds(CR, D, K, cls, ML, H, 'main', k).items() if np.isfinite(p).mean() > 0.99}
        strat[t] = {}
        for grp, sel in (('multi', multi), ('single', ~multi)):
            ok = sel & np.isfinite(Y[:, k])
            strat[t][grp] = {m: float(np.nanmean(np.abs(p[ok] - Y[ok, k]))) for m, p in P.items()}
            strat[t][grp + '_n_sys'] = int(len(set(names[ok])))
    E['stratified'] = strat
    # detection of several positive exponents from the projected estimate (h strictly above lambda1)
    det = (Pj[:, 3] - Pj[:, 2]) > 1e-6
    det_raw_piece = piece >= 2
    sysdet = {}
    for n in np.unique(names):
        m = names == n
        sysdet[n] = dict(p=psys[n], frac_detected=float(det[m].mean()))
    E['hyper_detection'] = dict(record_tpr=float(det[multi].mean()), record_fpr=float(det[~multi].mean()),
                                system_tpr=float(np.mean([v['frac_detected'] > 0.5 for v in sysdet.values() if v['p'] >= 2])),
                                system_fpr=float(np.mean([v['frac_detected'] > 0.5 for v in sysdet.values() if v['p'] < 2])),
                                n_multi_sys=int(sum(v['p'] >= 2 for v in sysdet.values())), n_single_sys=int(sum(v['p'] < 2 for v in sysdet.values())),
                                by_system=sysdet)

    # ------------------------------------------------------------- D2 tail statistics against the strongest competitors
    t = 'd2'
    tails = {}
    k_err = system_mae(Pj[:, 0], Y[:, 0], names)
    for m in ('Takens-tuned', 'GP-tuned', 'Takens-tuned+recal', 'GP-tuned+recal', 'catch22 + GBM'):
        p = cls['main'][m] if m in cls['main'] else ML['catch22']['main'][:, 0]
        e = system_mae(p, Y[:, 0], names)
        ks = sorted(set(e) & set(k_err))
        a = np.array([k_err[x] for x in ks]); b = np.array([e[x] for x in ks])
        rng = np.random.default_rng(0)
        bs = [];
        for _ in range(4000):
            i = rng.integers(0, len(ks), len(ks))
            bs.append(np.sum(b[i] > 0.5) - np.sum(a[i] > 0.5))
        tails[m] = dict(n_sys=len(ks), large_kappa=int(np.sum(a > 0.5)), large_other=int(np.sum(b > 0.5)),
                        large_diff_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                        p90_kappa=float(np.percentile(a, 90)), p90_other=float(np.percentile(b, 90)),
                        median_kappa=float(np.median(a)), median_other=float(np.median(b)),
                        mean_kappa=float(a.mean()), mean_other=float(b.mean()),
                        sign_p=float(binomtest(int(np.sum(a < b)), int(np.sum(a != b))).pvalue),
                        wilcoxon_p=float(wilcoxon(a, b).pvalue), win=float(np.mean(a < b)))
    E['d2_tails'] = tails
    # Holm correction over the four invariants for KAPPA against the strongest competitor of each invariant
    ps = {tt: E['main'][tt]['paired'] for tt in TN}
    best = {}
    for tt in TN:
        T = E['main'][tt]['all']
        cands = [(m, r['mae']) for m, r in T.items() if m not in ('KAPPA', 'KAPPA (raw heads)', 'training mean')]
        best[tt] = min(cands, key=lambda x: x[1])[0]
    praw = np.array([ps[tt][best[tt]]['p'] for tt in TN])
    order = np.argsort(praw); holm = np.zeros(4); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (4 - r) * praw[i])); holm[i] = run
    E['holm'] = {tt: dict(competitor=best[tt], p=float(praw[i]), p_holm=float(holm[i])) for i, tt in enumerate(TN)}

    # ------------------------------------------------------------- signed error of tuned classical D2 estimators by noise
    gb = {}
    for s in ('main', 'noise30'):
        dd = D[s]
        for m in ('GP-tuned', 'Takens-tuned'):
            p = cls[s][m]; ok = np.isfinite(p) & np.isfinite(dd['Y'][:, 0])
            for nz in np.unique(dd['noise'][ok]):
                sel = ok & (dd['noise'] == nz)
                gb.setdefault(m, {})[f'{nz:.2f}'] = dict(bias=float(np.nanmean(p[sel] - dd['Y'][sel, 0])), mae=float(np.nanmean(np.abs(p[sel] - dd['Y'][sel, 0]))))
        kk = K[0][f'proj_{s}'][:, 0]; ok = np.isfinite(kk) & np.isfinite(dd['Y'][:, 0])
        for nz in np.unique(dd['noise'][ok]):
            sel = ok & (dd['noise'] == nz)
            gb.setdefault('KAPPA', {})[f'{nz:.2f}'] = dict(bias=float(np.nanmean(kk[sel] - dd['Y'][sel, 0])), mae=float(np.nanmean(np.abs(kk[sel] - dd['Y'][sel, 0]))))
    E['d2_bias_noise'] = gb

    # ------------------------------------------------------------- reliability indicators
    dist = np.sqrt((W * (Rw - Pj) ** 2).sum(1))
    err4 = np.abs(Pj - Y)
    q = np.nanpercentile(dist[fin], [0, 20, 40, 60, 80, 100])
    bins = []
    for i in range(5):
        sel = fin & (dist >= q[i]) & (dist <= q[i + 1])
        bins.append(dict(lo=float(q[i]), hi=float(q[i + 1]), mae=np.nanmean(err4[sel], 0).tolist(), n=int(sel.sum())))
    # records left unchanged, moved records by quartile of the distance, and all records by the estimated D_KY
    moved_ = dist > 1e-6
    rel_moved = [dict(lo=0.0, hi=0.0, mae=np.nanmean(err4[~moved_], 0).tolist(), n=int((~moved_).sum()), label='unchanged',
                      dky_est=float(np.mean(Pj[~moved_, 1])))]
    qm = np.quantile(dist[moved_], [0, .25, .5, .75, 1])
    for i in range(4):
        sel = moved_ & (dist >= qm[i]) & (dist <= qm[i + 1])
        rel_moved.append(dict(lo=float(qm[i]), hi=float(qm[i + 1]), mae=np.nanmean(err4[sel], 0).tolist(), n=int(sel.sum()), label=f'Q{i + 1}'))
    rel_dky = []
    for a, b in ((2, 2.5), (2.5, 3), (3, 4), (4, 99)):
        sel = (Pj[:, 1] >= a) & (Pj[:, 1] < b)
        rel_dky.append(dict(lo=a, hi=b, mae=np.nanmean(err4[sel], 0).tolist(), n=int(sel.sum()), share=float(sel.mean())))
    # per-system: mean distance moved against mean error (rank correlation)
    sd, se = [], []
    for n in np.unique(names):
        m = (names == n) & fin
        if m.sum():
            sd.append(dist[m].mean()); se.append(np.nanmean(np.abs(Pj[m, 1] - Y[m, 1])) + np.nanmean(np.abs(Pj[m, 2:] - Y[m, 2:])))
    sig = {s: cls[s]['Diks-sigma'] for s in ('main', 'noise30', 'color')}
    sig_rel = {s: v / np.sqrt(np.clip(1 - v ** 2, 1e-3, None)) for s, v in sig.items()}
    nz_main = D['main']['noise']
    E['reliability'] = dict(dist_bins=bins, moved_bins=rel_moved, dky_bins=rel_dky, rho_system=float(spearmanr(sd, se).correlation),
                            sigma_est={f'main|{nz:.2f}': [float(np.nanmedian(sig_rel['main'][nz_main == nz])), float(np.nanpercentile(sig_rel['main'][nz_main == nz], 90))] for nz in np.unique(nz_main)},
                            sigma_est_030=[float(np.nanmedian(sig_rel['noise30'])), float(np.nanpercentile(sig_rel['noise30'], 10))],
                            out_of_range_030=float(np.mean(sig_rel['noise30'] > 0.25)), out_of_range_main=float(np.mean(sig_rel['main'] > 0.25)),
                            out_of_range_main_020=float(np.mean(sig_rel['main'][nz_main == 0.2] > 0.25)))

    # ------------------------------------------------------------- coloured measurement noise
    dc = D['color']
    col = {}
    for k, tt in enumerate(TN):
        P = {m: p for m, p in CR_all_preds(CR, D, K, cls, ML, H, 'color', k).items() if np.isfinite(p).mean() > 0.99}
        col[tt] = {}
        for m, p in P.items():
            ok = np.isfinite(p) & np.isfinite(dc['Y'][:, k])
            col[tt][m] = {'all': float(np.nanmean(np.abs(p[ok] - dc['Y'][ok, k])))}
            for kind in np.unique(dc['kind']):
                for nz in np.unique(dc['noise']):
                    sel = ok & (dc['kind'] == kind) & (dc['noise'] == nz)
                    col[tt][m][f'{kind}|{nz:.2f}'] = float(np.nanmean(np.abs(p[sel] - dc['Y'][sel, k])))
                sel = ok & (dc['kind'] == kind)
                col[tt][m][kind] = float(np.nanmean(np.abs(p[sel] - dc['Y'][sel, k])))
    E['color'] = col
    E['color_violations'] = dict(raw=violations(K[0]['raw_color']), proj=violations(K[0]['proj_color']))

    # ------------------------------------------------------------- further experiments
    for fn, key in (('ext_factorial.json', 'factorial'), ('ext_nested.json', 'nested'), ('sensitivity.json', 'sensitivity'),
                    ('lyap_convergence.json', 'lyap_convergence'), ('d2_convergence.json', 'd2_convergence'),
                    ('sweep_scan.json', 'sweep_scan'), ('ref_lyap_sweep.json', 'sweep_ref'), ('measured_longrecord.json', 'measured_long')):
        v = jload(fn)
        if v is not None:
            E[key] = v
    fn = os.path.join(RES, 'ext_lowrate.npz')
    if os.path.exists(fn):
        L = np.load(fn)
        Z = np.load(os.path.join(ROOT, 'data', 'windows_lowrate.npz'), allow_pickle=True)
        Yl = targets(Z['name'], Z['ppp'], LIB)
        lr = {}
        for k, tt in enumerate(TN):
            ok = np.isfinite(Yl[:, k])
            lr[tt] = {'KAPPA, library at 30 samples per period': float(np.nanmean(np.abs(L['proj_main'][ok, k] - Yl[ok, k]))),
                      'KAPPA, extended library': float(np.nanmean(np.abs(L['proj_ext'][ok, k] - Yl[ok, k])))}
            for m in [x[4:] for x in L.files if x.startswith('cls|')]:
                col_k = {'GP-tuned': 0, 'Takens-tuned': 0, 'GP-tuned(DKY)': 1, 'Takens-tuned(DKY)': 1, 'Rosenstein-tuned': 2, 'Rosenstein-tuned(h)': 3}[m]
                if col_k == k:
                    lr[tt][m] = float(np.nanmean(np.abs(L[f'cls|{m}'][ok] - Yl[ok, k])))
        E['lowrate'] = lr
    fn = os.path.join(RES, 'ext_colorext.npz')
    if os.path.exists(fn):
        L = np.load(fn)
        Z = np.load(os.path.join(ROOT, 'data', 'windows_color.npz'), allow_pickle=True)
        Yc = targets(Z['name'], Z['ppp'], LIB); kind = Z['kind'].astype(str)
        Kc = K[0]['proj_color']
        ce = {}
        for k, tt in enumerate(TN):
            ce[tt] = {}
            for kd in ('all', 'ar1_2', 'ar1_10', 'pink'):
                ok = np.isfinite(Yc[:, k]) & ((kind == kd) if kd != 'all' else True)
                r = {'KAPPA, white-noise library': float(np.nanmean(np.abs(Kc[ok, k] - Yc[ok, k]))),
                     'KAPPA, extended library': float(np.nanmean(np.abs(L['proj_ext'][ok, k] - Yc[ok, k])))}
                for m in [x[4:] for x in L.files if x.startswith('cls|')]:
                    col_k = {'GP-tuned': 0, 'Takens-tuned': 0, 'Takens-tuned(DKY)': 1, 'Kantz-tuned': 2, 'Kantz-tuned(h)': 3}[m]
                    if col_k == k:
                        v = L[f'cls|{m}']; o2 = ok & np.isfinite(v)
                        r[m] = float(np.nanmean(np.abs(v[o2] - Yc[o2, k])))
                ce[tt][kd] = r
        E['colorext'] = ce
    fn = os.path.join(RES, 'ext_sweep.npz')
    ref = jload('ref_lyap_sweep.json')
    if os.path.exists(fn) and ref is not None:
        S = np.load(fn, allow_pickle=True)
        out = {}
        for n in np.unique(S['name']):
            r = ref[n]; lam = np.array(r['lam'])
            lam_nf = np.delete(lam, np.argmin(np.abs(lam)))
            h = float(np.clip(lam_nf, 0, None).sum())
            ok_chaos = lam[0] * r['period'] >= 0.02 and min(r['lam_half1'][0], r['lam_half2'][0]) > 0 and \
                abs(r['lam_half1'][0] - r['lam_half2'][0]) <= 0.45 * lam[0] and abs(r['dky_h1'] - r['dky_h2']) < 0.15
            m = S['name'] == n
            rec = {}
            obs_all = S['obs'] if 'obs' in S.files else np.zeros(len(S['name']), int)
            for ob in np.unique(obs_all):
              for nz in np.unique(S['noise']):
                for N in np.unique(S['N']):
                    sel = m & (S['noise'] == nz) & (S['N'] == N) & (obs_all == ob)
                    rec[('sum|' if ob == -1 else '') + f'{nz:.2f}|{int(N)}'] = dict(dky=float(S['proj'][sel, 1].mean()), ratio=float(np.exp(S['proj'][sel, 3] - S['proj'][sel, 2]).mean()),
                                                      detected=float(np.mean(S['proj'][sel, 3] - S['proj'][sel, 2] > 1e-6)),
                                                      ratio_raw=float(np.exp(S['raw'][sel, 3] - S['raw'][sel, 2]).mean()),
                                                      eck_npos=float(np.nanmean(S['eck'][sel, 2])), eck_ratio=float(np.nanmean(S['eck'][sel, 1] / S['eck'][sel, 0])))
            out[n] = dict(eps=r['eps'], lam=lam.tolist(), h=h, lam1=float(lam[0]), ratio=h / lam[0], dky=r['dky'], p=n_positive(lam),
                          chaotic=bool(ok_chaos), period=r['period'], est=rec)
        E['sweep'] = out
    fn = os.path.join(RES, 'ext_measured.npz')
    if os.path.exists(fn):
        M = np.load(fn, allow_pickle=True)
        meas = {}
        for grp, sel in (('laser', M['name'] == 'laser'), ('erossler', np.char.startswith(M['name'].astype(str), 'erossler'))):
            for N in (1000, 2000):
                s2 = sel & (M['N'] == N)
                ent = dict(n=int(s2.sum()), proj_mean=np.mean(M['proj'][s2], 0).tolist(), proj_sd=np.std(M['proj'][s2], 0).tolist(),
                           raw_mean=np.mean(M['raw'][s2], 0).tolist(), viol_raw=violations(M['raw'][s2]), ppp=float(np.mean(M['ppp'][s2])),
                           sigma_est=float(np.median(M['sigma_est'][s2])), single_exponent=float(np.mean(M['proj'][s2, 3] - M['proj'][s2, 2] < 1e-6)))
                for key in [x for x in M.files if x.startswith('cls|')]:
                    v = M[key][s2]
                    ent[key[4:]] = [float(np.nanmean(v)), float(np.nanstd(v))]
                meas[f'{grp}|{N}'] = ent
        meas['records'] = dict(name=M['name'].tolist(), N=M['N'].tolist(), proj=M['proj'].tolist(), raw=M['raw'].tolist(), ppp=M['ppp'].tolist(),
                               **{k[4:]: M[k].tolist() for k in M.files if k.startswith('cls|')})
        E['measured'] = meas


def CR_all_preds(CR, D, K, cls, ML, H, s, k):
    """Predictions of every method for set s and target k (same assembly as collect_results.all_preds)."""
    MLN = {'minirocket': 'MiniRocket + ridge', 'catch22': 'catch22 + GBM', 'cnn': 'InceptionTime-CNN'}
    P = {'KAPPA': K[0][f'proj_{s}'][:, k], 'KAPPA (raw heads)': K[0][f'raw_{s}'][:, k]}
    for m in ML:
        P[MLN[m]] = ML[m][s][:, k]
    if k == 0:
        for m in ('GP-tuned', 'Takens-tuned', 'Diks-tuned', 'GP-tuned+recal', 'Takens-tuned+recal'):
            P[m] = cls[s][m]
    elif k == 1:
        P['GP-tuned (to D_KY)'] = cls[s]['GP-tuned(DKY)']; P['Takens-tuned (to D_KY)'] = cls[s]['Takens-tuned(DKY)']
        P['GP-tuned+recal (to D_KY)'] = cls[s]['GP-tuned+recal(DKY)']; P['Takens-tuned+recal (to D_KY)'] = cls[s]['Takens-tuned+recal(DKY)']
    elif k == 2:
        P['Rosenstein-tuned'] = cls[s]['Rosenstein-tuned']; P['Kantz-tuned'] = cls[s]['Kantz-tuned']
    else:
        P['Rosenstein-tuned (to h)'] = cls[s]['Rosenstein-tuned(h)']; P['Kantz-tuned (to h)'] = cls[s]['Kantz-tuned(h)']
    return P
