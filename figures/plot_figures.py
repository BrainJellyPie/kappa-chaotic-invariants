"""Figures 2-7 of the paper and the supplementary figures, drawn from results/experiment_data.json only.
python plot_figures.py [fig2 fig3 ...]"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
E = json.load(open(os.path.join(ROOT, 'results', 'experiment_data.json')))
LIB = json.load(open(os.path.join(ROOT, 'results', 'library.json')))
plt.rcParams.update({'font.family': 'Inter', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic',
                     'mathtext.bf': 'Inter:bold', 'mathtext.cal': 'Inter:italic', 'mathtext.sf': 'Inter', 'font.size': 10.5,
                     'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.labelsize': 10.5, 'xtick.labelsize': 9.5,
                     'ytick.labelsize': 9.5, 'legend.fontsize': 9.2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#3d4152', 'axes.linewidth': 0.8, 'xtick.color': '#3d4152', 'ytick.color': '#3d4152',
                     'axes.labelcolor': '#22223b', 'text.color': '#22223b', 'legend.frameon': False, 'axes.grid': True,
                     'grid.color': '#e6e8f0', 'grid.linewidth': 0.6, 'savefig.dpi': 300, 'pdf.fonttype': 42})
INK = '#22223b'; KC = '#ff3d6e'; KC2 = '#ff8a3d'; KDARK = '#c2123f'
COL = {'KAPPA': KC, 'KAPPA (raw heads)': '#ff9bb3', 'GP-tuned': '#2f6fde', 'Takens-tuned': '#1fa2e6', 'Diks-tuned': '#1fb39a',
       'GP-tuned+recal': '#6d8cf0', 'Takens-tuned+recal': '#55c2f0', 'GP-plateau': '#a7b8de', 'Diks': '#9fd8cc',
       'MiniRocket + ridge': '#7b3fe4', 'InceptionTime-CNN': '#c13ad6', 'catch22 + GBM': '#a99bf7', 'training mean': '#cdd3df',
       'Rosenstein-tuned': '#2f6fde', 'Rosenstein-tuned (to h)': '#2f6fde', 'Kantz-tuned': '#0e9aa7', 'Kantz-tuned (to h)': '#0e9aa7',
       'GP-tuned (to D_KY)': '#2f6fde', 'Takens-tuned (to D_KY)': '#1fa2e6', 'GP-tuned+recal (to D_KY)': '#6d8cf0',
       'Takens-tuned+recal (to D_KY)': '#55c2f0', 'Eckmann': '#64748b', 'Eckmann(h)': '#64748b', 'Eckmann-KY': '#64748b',
       'GP (nolds)': '#8fb4f2', 'GP (nolds,DKY)': '#8fb4f2', 'Rosenstein (nolds)': '#8fb4f2', 'CorrInt': '#b4c3ef',
       'MLE (Levina-Bickel)': '#9aaaf0', 'TwoNN': '#c6cbe0'}
NAME = {'KAPPA': 'KAPPA', 'KAPPA (raw heads)': 'KAPPA, raw estimates', 'GP-tuned': 'Tuned GP', 'Takens-tuned': 'Tuned Takens ML',
        'Diks-tuned': 'Tuned Diks GKA', 'GP-tuned+recal': 'Bias-corrected GP', 'Takens-tuned+recal': 'Bias-corrected Takens ML',
        'GP-plateau': 'GP plateau search', 'Diks': 'Untuned Diks GKA', 'MiniRocket + ridge': 'MiniRocket + ridge',
        'InceptionTime-CNN': 'InceptionTime', 'catch22 + GBM': 'catch22 + GBM', 'training mean': 'Training mean',
        'Rosenstein-tuned': 'Tuned Rosenstein', 'Rosenstein-tuned (to h)': 'Tuned Rosenstein', 'Kantz-tuned': 'Tuned Kantz',
        'Kantz-tuned (to h)': 'Tuned Kantz', 'GP-tuned (to D_KY)': 'Tuned GP', 'Takens-tuned (to D_KY)': 'Tuned Takens ML',
        'GP-tuned+recal (to D_KY)': 'Bias-corrected GP', 'Takens-tuned+recal (to D_KY)': 'Bias-corrected Takens ML',
        'Eckmann': 'Eckmann (nolds)', 'Eckmann(h)': 'Eckmann (nolds)', 'Eckmann-KY': 'Eckmann (nolds)', 'GP (nolds)': 'GP (nolds), tuned $m$',
        'GP (nolds,DKY)': 'GP (nolds), tuned $m$', 'Rosenstein (nolds)': 'Rosenstein (nolds), tuned $m$', 'CorrInt': 'CorrInt',
        'MLE (Levina-Bickel)': 'Levina–Bickel', 'TwoNN': 'TwoNN'}
TLAB = {'d2': '$D_2$', 'dky': r'$D_{\mathrm{KY}}$', 'loglam': r'$\log\lambda_1$', 'logh': r'$\log h$'}


def title(ax, letter, text, x=-0.02):
    ax.set_title(f'({letter})  {text}', loc='left', x=x, pad=7)


def grad_cmap(c):
    r = np.array(to_rgb(c))
    return LinearSegmentedColormap.from_list('g', [tuple(1 - 0.55 * (1 - r)), tuple(r)])


def gbar(ax, y, v, c, h=0.68, kappa=False):
    cm = LinearSegmentedColormap.from_list('k', [KC2, KC]) if kappa else grad_cmap(c)
    grad = np.linspace(0, 1, 256)[None, :]
    ax.imshow(grad, extent=(0, v, y - h / 2, y + h / 2), aspect='auto', cmap=cm, zorder=2)
    ax.add_patch(Rectangle((0, y - h / 2), v, h, fc='none', ec='none'))


def bars(ax, table, order=None, n=11, xlabel='', key='mae', ci=True, fmt='{:.3f}'):
    items = sorted(table.items(), key=lambda kv: kv[1][key])
    items = [kv for kv in items if kv[0] != 'KAPPA (raw heads)'][:n]
    ys = np.arange(len(items))[::-1]
    xmax = max(kv[1]['ci'][1] if ci and 'ci' in kv[1] else kv[1][key] for kv in items)
    for y, (m, r) in zip(ys, items):
        gbar(ax, y, r[key], COL.get(m, '#8a95b0'), kappa=(m == 'KAPPA'))
        if ci and 'ci' in r:
            ax.plot(r['ci'], [y, y], color=INK, lw=1.2, zorder=3)
        ax.text((r['ci'][1] if ci and 'ci' in r else r[key]) + 0.015 * xmax, y, fmt.format(r[key]), va='center', fontsize=9,
                color=KDARK if m == 'KAPPA' else INK, weight='bold' if m == 'KAPPA' else 'normal')
    ax.set_yticks(ys); ax.set_yticklabels([NAME.get(m, m) for m, _ in items])
    for t, (m, _) in zip(ax.get_yticklabels(), items):
        if m == 'KAPPA':
            t.set_color(KDARK); t.set_fontweight('bold')
    ax.set_ylim(-0.6, len(items) - 0.4); ax.set_xlim(0, 1.18 * xmax)
    ax.grid(axis='y', visible=False); ax.set_xlabel(xlabel)
    ax.tick_params(axis='y', length=0)


def save(fig, name):
    for ext in ('pdf',):
        fig.savefig(os.path.join(HERE, f'{name}.{ext}'), bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('saved', name)


# ======================================================================================== Figure 2
def fig2():
    chk = E['check']; lib = E['library']; dc = E.get('d2_convergence', {})
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 8.6))
    plt.subplots_adjust(wspace=0.36, hspace=0.5)
    # (a) catalogue against computed D2
    ax = axs[0, 0]
    for n, a in chk.items():
        if a.get('catalogue_d2') is None or a.get('d2') is None or not np.isfinite(a['d2']):
            continue
        inc = not a['reasons'] and a.get('d2_ok')
        ax.scatter(a['d2'], a['catalogue_d2'], s=34 if inc else 24, marker='o' if inc else 'x',
                   color='#5b5bf0' if inc else '#a3acbf', ec='white' if inc else None, lw=0.6, zorder=3 if inc else 2)
    lo, hi = 0.7, 3.4
    ax.plot([lo, hi], [lo, hi], ls='--', color=INK, lw=1); ax.fill_between([lo, hi], [lo - 0.1, hi - 0.1], [lo + 0.1, hi + 0.1], color=KC, alpha=0.08)
    ax.set_xlim(lo, hi); ax.set_ylim(0, 3.1)
    ax.scatter([], [], color='#5b5bf0', s=34, label='with $D_2$ reference'); ax.scatter([], [], color='#a3acbf', marker='x', label='no reference $D_2$')
    ax.legend(loc='upper left'); ax.set_xlabel('reference $D_2$ from long trajectories'); ax.set_ylabel('catalog $D_2$')
    title(ax, 'a', 'Catalog against long-trajectory $D_2$')
    # (b) convergence with the number of points, and the catalogue estimator on the same points
    ax = axs[0, 1]
    names = [n for n in lib if lib[n]['d2_ok'] and n in dc]
    if names:
        nn = np.array(dc[names[0]]['n'])
        G = np.array([np.array(dc[n]['d2']) - dc[n]['d2'][-1] for n in names])
        Gd = np.array([np.array(dc[n]['d2_dysts']) - dc[n]['d2'][-1] for n in names])
        for M, c, lab in ((G, '#5b5bf0', 'protocol of the reference values'), (Gd, '#a3acbf', 'estimator of the catalog, same points')):
            med = np.nanmedian(M, 0); q1, q3 = np.nanpercentile(M, [25, 75], 0)
            ax.fill_between(nn, q1, q3, color=c, alpha=0.18, lw=0); ax.plot(nn, med, '-o', color=c, ms=5, lw=2, label=lab)
        cat = np.array([chk[n]['catalogue_d2'] - dc[n]['d2'][-1] for n in names if chk[n].get('catalogue_d2') is not None])
        ax.axhspan(np.percentile(cat, 25), np.percentile(cat, 75), color=KC, alpha=0.1, lw=0)
        ax.axhline(np.median(cat), color=KC, lw=1.5, ls='--', label='catalog values')
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xscale('log'); ax.set_xticks(nn); ax.set_xticklabels([f'{v / 1000:g}k' for v in nn])
        ax.minorticks_off()
        ax.legend(loc='lower right', fontsize=8.6)
    ax.set_xlabel('points of the full-state trajectory'); ax.set_ylabel('$D_2$ minus value at 45k points')
    title(ax, 'b', 'Convergence of the reference $D_2$')
    # (c) inclusion criteria
    ax = axs[0, 2]
    reasons = {}
    for n, a in chk.items():
        for r in a['reasons']:
            reasons[r] = reasons.get(r, 0) + 1
    lab = {'lambda1 unstable': '$\\lambda_1$ not converged', 'D_KY unstable': '$D_{\\mathrm{KY}}$ not converged', 'no flow exponent': 'no flow exponent',
           'not chaotic': 'not chaotic', 'not dissipative': 'not dissipative', 'D_KY out of range': '$D_{\\mathrm{KY}}$ outside [2, 8]', 'no spectrum': 'no spectrum'}
    inc = sum(1 for a in chk.values() if not a['reasons']); wref = sum(1 for v in lib.values() if v['d2_ok'])
    rows = [('included', inc, 'k'), ('with $D_2$ reference', wref, 'p')] + sorted([(lab.get(k, k), v, 'g') for k, v in reasons.items()], key=lambda x: -x[1])
    for i, (l, v, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        if kind == 'k':
            gbar(ax, y, v, KC, kappa=True)
        else:
            gbar(ax, y, v, '#7b3fe4' if kind == 'p' else '#9aa6bd')
        ax.text(v + 1.5, y, str(v), va='center', fontsize=9.5, weight='bold' if kind != 'g' else 'normal')
    ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([r[0] for r in rows]); ax.tick_params(axis='y', length=0)
    ax.get_yticklabels()[0].set_color(KDARK); ax.get_yticklabels()[0].set_fontweight('bold')
    ax.get_yticklabels()[1].set_color('#6d28d9'); ax.get_yticklabels()[1].set_fontweight('bold')
    ax.set_xlim(0, 130); ax.set_ylim(-0.6, len(rows) - 0.4); ax.grid(axis='y', visible=False); ax.set_xlabel('number of systems')
    title(ax, 'c', 'Inclusion criteria')
    # (d) library diversity
    ax = axs[1, 0]
    fam_c = {'dysts': '#5b5bf0', 'Lorenz96Ring': '#1fb39a', 'RosslerRing': '#f0a01f', 'LorenzChain': '#1fa2e6'}
    fam_l = {'dysts': 'dysts flows', 'Lorenz96Ring': 'Lorenz-96 rings', 'RosslerRing': 'Rössler rings', 'LorenzChain': 'Lorenz chains'}
    for f in fam_c:
        sel = [n for n, v in lib.items() if v['family'] == f]
        x = [lib[n]['dky'] for n in sel]; y = [lib[n]['lam1'] * lib[n]['period'] for n in sel]
        ok = [lib[n]['d2_ok'] for n in sel]
        ax.scatter([a for a, o in zip(x, ok) if o], [b for b, o in zip(y, ok) if o], s=32, color=fam_c[f], ec='white', lw=0.5, label=fam_l[f], zorder=3)
        ax.scatter([a for a, o in zip(x, ok) if not o], [b for b, o in zip(y, ok) if not o], s=32, fc='none', ec=fam_c[f], lw=1.3, zorder=3)
    ext = E['external']
    ax.scatter([v['dky'] for v in ext.values()], [v['lam1'] * v['period'] for v in ext.values()], marker='*', s=110, color=KC, zorder=4, label='Mackey–Glass (test only)')
    ax.scatter([], [], s=32, fc='none', ec=INK, lw=1.2, label='no reference $D_2$')
    ax.set_yscale('log'); ax.set_xlabel('reference $D_{\\mathrm{KY}}$'); ax.set_ylabel('$\\lambda_1\\times$ dominant period')
    ax.legend(loc='upper left', ncol=2, fontsize=8.4, columnspacing=0.8, handletextpad=0.3)
    ax.set_ylim(0.04, 60)
    title(ax, 'd', 'Library diversity')
    # (e) references in the plane of D_KY and h / lambda1 with the generalized admissible set
    ax = axs[1, 1]
    xs = np.linspace(1.6, 7.2, 400)
    pm = np.maximum(np.floor(xs) - 1, 1)
    ax.fill_between(xs, 1, np.where(xs >= 2, pm, 1), color=KC, alpha=0.1, step='post', lw=0)
    ax.step(xs, np.where(xs >= 2, pm, np.nan), where='post', color=KC, lw=1.4, ls='--')
    npos = E.get('n_positive', {})
    for n, v in lib.items():
        r = v['h'] / v['lam1']
        multi = npos.get(n, 1) >= 2
        ax.scatter(v['dky'], r, s=36 if multi else 22, color='#7b3fe4' if multi else '#5b5bf0', ec='white', lw=0.5, zorder=3, alpha=0.95 if multi else 0.7)
    ax.scatter([], [], color='#7b3fe4', s=36, label='two or more positive exponents'); ax.scatter([], [], color='#5b5bf0', s=22, label='one positive exponent')
    ax.text(6.95, 4.75, '$\\mathcal{C}$', fontsize=16, color=KDARK, ha='right')
    ax.text(2.05, 2.75, '$D_{\\mathrm{KY}} \\geq 1 + \\lceil h/\\lambda_1 \\rceil$', fontsize=9.5, color=KDARK)
    ax.set_xlim(1.7, 7.0); ax.set_ylim(0.85, 5.2); ax.set_xlabel('reference $D_{\\mathrm{KY}}$'); ax.set_ylabel('reference $h/\\lambda_1$')
    ax.legend(loc='upper left', fontsize=8.6)
    title(ax, 'e', 'Reference values and the admissible set')
    # (f) long-trajectory references against literature values
    ax = axs[1, 2]
    lit = [('Lorenz  $D_2$', E['library'].get('Lorenz', {}).get('d2'), 2.05), ('Lorenz  $D_{\\mathrm{KY}}$', E['library'].get('Lorenz', {}).get('dky'), 2.06)]
    for tau, d2l, kyl in ((17, 1.95, 2.13), (23, 2.44, 2.82), (30, None, 3.58)):
        k = f'MackeyGlass_tau{tau}'
        if k in ext:
            if d2l is not None and np.isfinite(ext[k]['d2']):
                lit.append((f'MG $\\tau$={tau}  $D_2$', ext[k]['d2'], d2l))
            lit.append((f'MG $\\tau$={tau}  $D_{{\\mathrm{{KY}}}}$', ext[k]['dky'], kyl))
    for i, (l, ours, ref) in enumerate(lit):
        y = len(lit) - 1 - i
        ax.scatter(ref, y, marker='D', s=48, color=INK, zorder=3); ax.scatter(ours, y, s=60, color=KC, zorder=4, ec='white', lw=0.6)
    ax.scatter([], [], marker='D', color=INK, label='literature'); ax.scatter([], [], color=KC, label='this work')
    ax.set_yticks(range(len(lit))[::-1]); ax.set_yticklabels([l for l, _, _ in lit]); ax.tick_params(axis='y', length=0)
    ax.legend(loc='lower right'); ax.set_xlabel('dimension'); ax.grid(axis='y', visible=False)
    title(ax, 'f', 'Long-trajectory against literature values')
    save(fig, 'fig2_references')


# ======================================================================================== Figure 3
def fig3():
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 8.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    plt.subplots_adjust(wspace=0.42, hspace=0.5)
    for row, t in enumerate(('d2', 'dky')):
        T = E['main'][t]
        ax = axs[row, 0]
        bars(ax, T['subset'], n=11, xlabel=f'{TLAB[t]} mean absolute error')
        title(ax, 'ad'[row], f'{TLAB[t]} on held-out systems')
        ax = axs[row, 1]
        A = T['all']
        show = [m for m in A if m not in ('KAPPA (raw heads)', 'training mean', 'GP-plateau', 'Diks')]
        ends = {}
        for m in sorted(show, key=lambda m: -A[m]['mae']):
            bn = A[m]['by_noise']; xs = [float(k) for k in bn]; ys = list(bn.values())
            isk = m == 'KAPPA'
            ax.plot(xs, ys, marker='o', color=COL.get(m, '#999'), lw=3 if isk else 1.4, ms=6 if isk else 4, zorder=5 if isk else 3,
                    ls='--' if 'recal' in m else '-')
            ends[m] = ys[-1]
        lo_, hi_ = ax.get_ylim(); gap = 0.052 * (hi_ - lo_)
        order = sorted(ends, key=lambda m: ends[m]); pos = [ends[m] for m in order]
        for _ in range(200):                                     # spread the end labels to a minimum vertical gap
            moved = False
            for i in range(1, len(pos)):
                if pos[i] - pos[i - 1] < gap:
                    d = (gap - (pos[i] - pos[i - 1])) / 2; pos[i] += d; pos[i - 1] -= d; moved = True
            if not moved:
                break
        for m, yv in zip(order, pos):
            isk = m == 'KAPPA'
            ax.text(0.205, yv, NAME.get(m, m), fontsize=8.6, va='center', color=KDARK if isk else COL.get(m, '#666'), weight='bold' if isk else 'normal')
        ax.set_xlim(-0.01, 0.2); ax.set_xticks([0, 0.05, 0.1, 0.2]); ax.set_xticklabels(['0', '0.05', '0.1', '0.2'])
        ax.set_xlabel('noise level $\\sigma$'); ax.set_ylabel(f'{TLAB[t]} MAE')
        title(ax, 'be'[row], f'{TLAB[t]} error against noise')
        ax = axs[row, 2]
        best = min([m for m in A if m not in ('KAPPA', 'KAPPA (raw heads)', 'training mean')], key=lambda m: A[m]['mae'])
        ek, eo = A['KAPPA']['sys_mae'], A[best]['sys_mae']
        ks = sorted(set(ek) & set(eo))
        a = np.array([ek[k] for k in ks]); b = np.array([eo[k] for k in ks])
        ax.scatter(b, a, s=26, color=np.where(a < b, KC, '#9aa6bd'), ec='white', lw=0.4, zorder=3)
        lo, hi = min(a.min(), b.min()) * 0.7, max(a.max(), b.max()) * 1.4
        ax.plot([lo, hi], [lo, hi], ls='--', color=INK, lw=1)
        ax.fill_between([lo, hi], [lo, lo], [lo, hi], color=KC, alpha=0.06)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.text(0.96, 0.06, f'KAPPA more accurate\non {100 * np.mean(a < b):.0f}% of systems', transform=ax.transAxes, ha='right', va='bottom',
                fontsize=9.5, color=KDARK, weight='bold')
        ax.set_xlabel(f'MAE of {NAME[best]}'); ax.set_ylabel('MAE of KAPPA')
        title(ax, 'cf'[row], f'{TLAB[t]} per system, paired')
    save(fig, 'fig3_main_accuracy')


# ======================================================================================== Figure 4
def fig4():
    fig = plt.figure(figsize=(16, 8.8))
    gs = fig.add_gridspec(2, 3, wspace=0.45, hspace=0.55, width_ratios=[1.25, 1, 1])
    # (a) violations
    ax = fig.add_subplot(gs[0, 0])
    V = E['violations']
    order = ['GP (nolds) + Eckmann', 'GP-tuned + Rosenstein-tuned', 'MiniRocket + ridge', 'InceptionTime-CNN', 'catch22 + GBM', 'KAPPA (raw heads)', 'KAPPA']
    lab = {'GP (nolds) + Eckmann': 'GP + Eckmann (nolds)', 'GP-tuned + Rosenstein-tuned': 'Tuned GP + tuned Rosenstein', 'InceptionTime-CNN': 'InceptionTime',
           'KAPPA (raw heads)': 'KAPPA, raw estimates'}
    keys = ['d2_gt_dky', 'dky_lt2', 'h_lt_lam', 'ky_pesin', 'any']
    M = np.array([[100 * V[m][k] for k in keys] for m in order if m in V])
    rows = [m for m in order if m in V]
    cm = LinearSegmentedColormap.from_list('v', ['#ffffff', '#c7c9f5', '#5b5bf0'])
    ax.imshow(M, cmap=cm, vmin=0, vmax=100, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, '<1%' if 0 < v < 0.5 else f'{v:.0f}%', ha='center', va='center', fontsize=9.5,
                    color='white' if v > 60 else (KDARK if rows[i] == 'KAPPA' else INK), weight='bold' if j == 4 or rows[i] == 'KAPPA' else 'normal')
    ax.add_patch(Rectangle((-0.5, len(rows) - 1.5), 5, 1, fc='none', ec=KC, lw=2))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab.get(m, m) for m in rows]); ax.get_yticklabels()[-1].set_color(KDARK); ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.set_xticks(range(5)); ax.set_xticklabels(['$D_2>D_{\\mathrm{KY}}$', '$D_{\\mathrm{KY}}<2$', '$h<\\lambda_1$', '$D_{\\mathrm{KY}}<1+$\n$\\lceil h/\\lambda_1\\rceil$', 'any'], fontsize=9)
    ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    title(ax, 'a', 'Violated relations (% of records)', x=-0.35)
    # (b) projection in the plane of D_KY and log h/lambda1
    ax = fig.add_subplot(gs[0, 1])
    S = E['consistency_scatter']; R = np.array(S['raw']); P = np.array(S['proj']); Y = np.array(S['y'])
    moved = np.abs(R - P).max(1) > 1e-9
    xs = np.linspace(1.5, 5.5, 300); pm = np.maximum(np.floor(xs) - 1, 1)
    ax.fill_between(xs, 0, np.log(pm), color=KC, alpha=0.1, step='post', lw=0)
    ax.step(xs, np.log(pm), where='post', color=KC, lw=1.2, ls='--')
    ax.scatter(R[~moved, 1], R[~moved, 3] - R[~moved, 2], s=6, color='#c9cedb', zorder=2, label='unchanged')
    ax.scatter(R[moved, 1], R[moved, 3] - R[moved, 2], s=12, fc='none', ec='#7b3fe4', lw=0.7, zorder=3, label='raw, moved')
    ax.scatter(P[moved, 1], P[moved, 3] - P[moved, 2], s=10, color=KC, zorder=4, label='projected')
    ax.set_xlim(1.6, 5.4); ax.set_ylim(-0.6, 1.3); ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel('predicted $D_{\\mathrm{KY}}$'); ax.set_ylabel('predicted $\\log h/\\lambda_1$')
    ax.legend(loc='upper left', fontsize=8.6, markerscale=1.5)
    title(ax, 'b', 'Projection onto the pieces $\\mathcal{C}_p$')
    # (c) error reduction against distance moved
    ax = fig.add_subplot(gs[0, 2])
    cat = np.array(S['cat']); d2 = np.array(S['d2']); er = np.array(S['er'])
    mv = d2 > 1e-12
    sq = lambda v: np.sign(v) * np.sqrt(np.abs(v))
    pyth = E['pythagoras']
    for c, col, lab in ((2, '#c9cedb', 'reference values outside $\\mathcal{C}$'), (1, '#7b3fe4', 'reference values in another piece'), (0, KC, 'reference values in the selected piece')):
        m = mv & (cat == c)
        ax.scatter(np.sqrt(d2[m]), sq(er[m]), s=9, color=col, zorder=3 if c == 0 else 2,
                   label=f"{lab} ({100 * pyth[str(c)]['bound']:.0f}%)")
    x = np.linspace(0, np.sqrt(d2[mv]).max() if mv.any() else 1, 50)
    ax.plot(x, x, color=INK, lw=1.2); ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel('distance moved $\\|\\hat\\theta-\\tilde\\theta\\|_W$'); ax.set_ylabel('error reduction ($\\sqrt{\\cdot}$ scale)')
    ax.legend(loc='lower left', fontsize=8.2, markerscale=1.6)
    title(ax, 'c', 'Error reduction by the projection')
    # (d) projection applied to every method
    ax = fig.add_subplot(gs[1, 0])
    F = E['factorial']
    meths = ['KAPPA heads', 'Strongest competitor for each invariant', 'Tuned classical estimators', 'catch22 + GBM', 'InceptionTime', 'MiniRocket + ridge']
    meths = [m for m in meths if m in F]
    labm = {'KAPPA heads': 'KAPPA, raw estimates', 'Strongest competitor for each invariant': 'Strongest method per invariant', 'Tuned classical estimators': 'Tuned Takens ML + tuned Kantz'}
    Mc = np.array([[100 * F[m]['viol_raw']['any']] + [100 * (F[m]['mae_proj'][k] / F[m]['mae_raw'][k] - 1) for k in range(4)] for m in meths])
    cmc = LinearSegmentedColormap.from_list('d', ['#ff3d6e', '#ffffff', '#5b5bf0'])
    ax.imshow(np.c_[np.zeros(len(meths)), Mc[:, 1:]], cmap=cmc, vmin=-6, vmax=6, aspect='auto')
    for i in range(len(meths)):
        ax.text(0, i, f'{Mc[i, 0]:.0f}% → 0%', ha='center', va='center', fontsize=9.2, weight='bold')
        for j in range(1, 5):
            ax.text(j, i, f'{Mc[i, j]:+.1f}%', ha='center', va='center', fontsize=9.2)
    ax.set_yticks(range(len(meths))); ax.set_yticklabels([labm.get(m, m) for m in meths])
    ax.get_yticklabels()[0].set_color(KDARK); ax.get_yticklabels()[0].set_fontweight('bold')
    ax.set_xticks(range(5)); ax.set_xticklabels(['violations', '$D_2$', '$D_{\\mathrm{KY}}$', '$\\log\\lambda_1$', '$\\log h$'])
    ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(0.5, color='white', lw=3)
    title(ax, 'd', 'Projection applied to every method (MAE change)', x=-0.42)
    for k, (t, let) in enumerate((('loglam', 'e'), ('logh', 'f'))):
        ax = fig.add_subplot(gs[1, 1 + k])
        bars(ax, E['main'][t]['subset'], n=9, xlabel=f'MAE of {TLAB[t]}  (log units)')
        title(ax, let, 'Largest exponent $\\lambda_1$' if t == 'loglam' else 'Entropy $h$')
    save(fig, 'fig4_consistency')


# ======================================================================================== Figure 5
def stress_lines(ax, getter, xs, xt, methods, ylabel, shade=None):
    for m in methods:
        ys = [getter(m, x) for x in xs]
        if any(v is None for v in ys):
            continue
        isk = m == 'KAPPA'
        ax.plot(range(len(xs)), ys, '-o', color=COL.get(m, '#999'), lw=3 if isk else 1.4, ms=6 if isk else 4, zorder=5 if isk else 3, label=NAME.get(m, m))
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xt); ax.set_ylabel(ylabel)
    for a, b in (shade or []):
        ax.axvspan(a, b, color='#e8e9fb', zorder=0, lw=0)


def fig5():
    fig, axs = plt.subplots(2, 4, figsize=(20, 8.8))
    plt.subplots_adjust(wspace=0.32, hspace=0.52)
    meth = ['KAPPA', 'GP-tuned', 'Diks-tuned', 'Takens-tuned', 'MiniRocket + ridge', 'InceptionTime-CNN', 'catch22 + GBM']
    ST = E['stress']; ref = ST['main_ref']['d2']
    def g_len(m, N):
        if N in (1000, 2000):
            return ref.get(m, {}).get('by_N_noise', {}).get(f'{N}|0.00', None) and 0.5 * (ref[m]['by_N_noise'][f'{N}|0.00'] + ref[m]['by_N_noise'][f'{N}|0.10'])
        r = ST['length']['d2'].get(m)
        return None if r is None else r['by_N'][str(N)]
    stress_lines(axs[0, 0], g_len, [500, 1000, 2000, 4000], ['500', '1000', '2000', '4000'], meth, '$D_2$ MAE', shade=[(-0.5, 0.5), (2.5, 3.5)])
    axs[0, 0].set_xlabel('record length $N$'); title(axs[0, 0], 'a', 'Unseen lengths')
    def g_nz(m, nz):
        if nz < 0.25:
            return ref.get(m, {}).get('by_noise', {}).get(f'{nz:.2f}')
        r = ST['noise30']['d2'].get(m); return None if r is None else r['mae']
    stress_lines(axs[0, 1], g_nz, [0.0, 0.05, 0.10, 0.20, 0.30], ['0', '0.05', '0.1', '0.2', '0.3'], meth, '$D_2$ MAE', shade=[(3.5, 4.5)])
    na = E.get('noiseaug', {}).get('d2', {}).get('KAPPA')
    if na:
        axs[0, 1].scatter([4.15], [na['mae']], marker='*', s=200, color=KC, zorder=6, ec='white', lw=0.6, label='KAPPA, library extended to $\\sigma$ = 0.30')
    axs[0, 1].set_xlabel('noise level $\\sigma$'); title(axs[0, 1], 'b', 'Unseen noise level')
    def g_rate(m, q):
        if q == 30:
            return ref.get(m, {}).get('by_N_noise', {}).get('2000|0.00') and 0.5 * (ref[m]['by_N_noise']['2000|0.00'] + ref[m]['by_N_noise']['2000|0.10'])
        r = ST['rate']['d2'].get(m); return None if r is None else r['by_ppp'][str(q)]
    stress_lines(axs[0, 2], g_rate, [15, 20, 30, 60], ['15', '20', '30', '60'], meth, '$D_2$ MAE', shade=[(-0.5, 1.5), (2.5, 3.5)])
    axs[0, 2].set_xlabel('samples per dominant period'); title(axs[0, 2], 'c', 'Unseen sampling rates')
    h, l = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=8, bbox_to_anchor=(0.5, 1.0), fontsize=9.6)
    # (d) coloured noise
    ax = axs[0, 3]
    C = E['color']; CX = E.get('colorext', {})
    kinds = [('ar1_2', '$\\tau_c = 2$'), ('ar1_10', '$\\tau_c = 10$'), ('pink', '$1/f$')]
    from matplotlib.patches import Patch
    xt, xl = [], []
    for g, t in enumerate(('d2', 'dky')):
        def comp(k):
            vals = {m: C[t][m][k] for m in C[t] if m not in ('KAPPA', 'KAPPA (raw heads)', 'training mean')}
            if CX:
                vals.update({m + ' *': v for m, v in CX[t][k].items() if not m.startswith('KAPPA')})
            return min(vals.values())
        for i, (k, lab) in enumerate(kinds):
            x0 = g * 3.6 + i
            ax.bar(x0 - 0.26, C[t]['KAPPA'][k], 0.25, color='#ffb3c4', ec='white', lw=0.5)
            if CX:
                ax.bar(x0, CX[t][k]['KAPPA, extended library'], 0.25, color=KC, ec='white', lw=0.5)
            ax.bar(x0 + 0.26, comp(k), 0.25, color='#9aa6bd', ec='white', lw=0.5)
            xt.append(x0); xl.append(lab)
        top = max(max(C[t]['KAPPA'][k] for k, _ in kinds), max(comp(k) for k, _ in kinds))
        ax.text(g * 3.6 + 1, top + 0.03, TLAB[t], ha='center', va='bottom', fontsize=11)
    hd = [Patch(fc='#ffb3c4'), Patch(fc=KC), Patch(fc='#9aa6bd')]
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=8.6); ax.set_ylabel('MAE')
    ax.legend(hd, ['KAPPA, white-noise library', 'KAPPA, extended library', 'strongest competing method'], loc='upper left', fontsize=8.2); ax.grid(axis='x', visible=False)
    ax.set_ylim(0, 0.86)
    title(ax, 'd', 'Colored measurement noise')
    # (e) leave-cluster-out
    ax = axs[1, 0]
    L = E['lco']; groups = [('d2', ['KAPPA', 'GP-tuned', 'Diks-tuned', 'Takens-tuned']), ('dky', ['KAPPA', 'GP-tuned(DKY)', 'Takens-tuned(DKY)'])]
    x = 0; ticks = []
    for t, ms in groups:
        for m in ms:
            key = {'GP-tuned(DKY)': 'GP-tuned (to D_KY)', 'Takens-tuned(DKY)': 'Takens-tuned (to D_KY)'}.get(m, m)
            c = COL.get(key, '#999')
            lso = E['kappa_ref_main'][t] if (key == 'KAPPA' and 'kappa_ref_main' in E) else E['main'][t]['all'][key]['mae']
            ax.bar(x - 0.18, lso, 0.34, color=c)
            ax.bar(x + 0.18, L[t][m]['mae'], 0.34, color=c, alpha=0.55, hatch='///', ec='white')
            ticks.append((x, NAME.get(key, key).replace('Tuned ', '').replace(' GKA', '').replace(' ML', ''))); x += 1
        x += 0.6
    ax.set_xticks([a for a, _ in ticks]); ax.set_xticklabels([b for _, b in ticks], rotation=30, ha='right', fontsize=9)
    from matplotlib.patches import Patch
    ax.legend([Patch(fc='#8a95b0'), Patch(fc='#8a95b0', alpha=0.55, hatch='///', ec='white')], ['leave-systems-out', 'leave-cluster-out'], loc='upper left', fontsize=8.6)
    ax.set_ylabel('MAE'); ax.grid(axis='x', visible=False); ax.set_ylim(0, 0.92)
    for xg, t, ms in ((1.5, 'd2', groups[0][1]), (5.6, 'dky', groups[1][1])):
        ax.text(xg, max(L[t][m]['mae'] for m in ms) + 0.04, TLAB[t], ha='center', va='bottom', fontsize=11)
    title(ax, 'e', 'Unseen dynamical families')
    # (f) library size
    ax = axs[1, 1]
    LC = E['learning_curve']; sizes = sorted(set(r['n_sys'] for r in LC))
    for key, c, ls, lab in (('kappa_d2', KC, '-', 'KAPPA, $D_2$'), ('gp_d2', '#2f6fde', '-', 'Tuned GP, $D_2$'),
                            ('kappa_dky', KC, '--', 'KAPPA, $D_{\\mathrm{KY}}$'), ('gp_dky', '#2f6fde', '--', 'Tuned GP, $D_{\\mathrm{KY}}$')):
        bysize = {}
        for r in LC:
            bysize.setdefault(r['size'] if r['size'] > 0 else 999, []).append(r[key])
        ks = sorted(bysize); mu = [np.mean(bysize[k]) for k in ks]; sd = [np.std(bysize[k]) for k in ks]
        xs_ = [k if k < 999 else np.mean([r['n_sys'] for r in LC if r['size'] < 0]) for k in ks]
        ax.plot(xs_, mu, ls=ls, marker='o', color=c, lw=2, ms=4, label=lab)
        ax.fill_between(xs_, np.array(mu) - sd, np.array(mu) + sd, color=c, alpha=0.08, lw=0)
    ax.set_xscale('log'); ax.set_xticks([8, 16, 32, 64]); ax.set_xticklabels(['8', '16', '32', '64']); ax.minorticks_off()
    ax.set_xlabel('training systems in the library'); ax.set_ylabel('MAE on held-out systems')
    ax.legend(loc='upper right', fontsize=8.4, ncol=2); title(ax, 'f', 'Library-size scaling')
    # (g) Mackey-Glass
    ax = axs[1, 2]
    taus = [17, 20, 23, 26, 30]; ext = E['external']
    rd2 = [ext[f'MackeyGlass_tau{t}']['d2'] for t in taus]; rky = [ext[f'MackeyGlass_tau{t}']['dky'] for t in taus]
    ax.plot(taus, rd2, '-s', color=INK, lw=2, label='reference $D_2$'); ax.plot(taus, rky, '--D', color=INK, lw=2, label='reference $D_{\\mathrm{KY}}$')
    mg = E['mg']
    for m, c in (('KAPPA', KC), ('GP-tuned', '#2f6fde')):
        for t, ls in (('d2', '-'), ('dky', '--')):
            key = m if t == 'd2' else {'GP-tuned': 'GP-tuned (to D_KY)'}.get(m, m)
            if key not in mg[t]:
                continue
            mu = [mg[t][key][f'MackeyGlass_tau{tt}|0.05'][0] for tt in taus]; sd = [mg[t][key][f'MackeyGlass_tau{tt}|0.05'][1] for tt in taus]
            ax.plot(taus, mu, ls=ls, marker='o', color=c, lw=2, ms=4, label=f'{NAME[m]}' if t == 'd2' else None)
            ax.fill_between(taus, np.array(mu) - sd, np.array(mu) + sd, color=c, alpha=0.1, lw=0)
    ax.set_xlabel('Mackey–Glass delay $\\tau$'); ax.set_ylabel('dimension'); ax.set_xticks(taus); ax.legend(loc='upper left', fontsize=8.4)
    title(ax, 'g', 'Out-of-library delay system ($\\sigma$ = 0.05)')
    # (h) low sampling rate extension
    ax = axs[1, 3]
    LR = E['lowrate']
    tt = ['d2', 'dky', 'loglam', 'logh']
    for i, t in enumerate(tt):
        r = LR[t]
        cls_best = min([k for k in r if not k.startswith('KAPPA')], key=lambda k: r[k])
        vals = [r['KAPPA, library at 30 samples per period'], r['KAPPA, extended library'], r[cls_best]]
        for j, (v, c, a) in enumerate(zip(vals, ['#ffb0c2', KC, '#2f6fde'], [1, 1, 1])):
            ax.bar(i + (j - 1) * 0.26, v, 0.24, color=c)
    from matplotlib.patches import Patch
    ax.set_xticks(range(4)); ax.set_xticklabels([TLAB[t] for t in tt]); ax.set_ylabel('MAE')
    ax.legend([Patch(fc='#ffb0c2'), Patch(fc=KC), Patch(fc='#2f6fde')], ['KAPPA, library at 30 per period', 'KAPPA, extended library', 'strongest classical estimator, tuned at these rates'], loc='upper left', fontsize=8.2)
    ax.set_ylim(0, 1.12)
    ax.grid(axis='x', visible=False); title(ax, 'h', '7.5 and 8.6 samples per period')
    save(fig, 'fig5_generalisation')


# ======================================================================================== Figure 6
def fig6():
    A = E['analysis']; edges = np.array(A['edges']); mlist = A['m_list']
    fig = plt.figure(figsize=(16, 8.8))
    gs = fig.add_gridspec(2, 3, wspace=0.38, hspace=0.5)
    gs2 = fig.add_gridspec(2, 3, wspace=0.62, hspace=0.5, left=0.1)
    cmap = LinearSegmentedColormap.from_list('rb', ['#2f6fde', '#ffffff', '#ff3d6e'])
    for i, nz in enumerate(('0.00', '0.10', '0.20')):
        ax = fig.add_subplot(gs[0, i])
        R = np.array(A['scale_maps'][nz]['spearman'])
        ext = (edges[0], edges[-1] if R.shape[1] == len(edges) else edges[0] + 0.05 * R.shape[1], mlist[0] - 0.5, mlist[-1] + 0.5)
        im = ax.imshow(R, aspect='auto', origin='lower', cmap=cmap, vmin=-0.8, vmax=0.8, extent=ext, interpolation='bicubic')
        xc = np.linspace(ext[0], ext[1], R.shape[1])
        ridge = [xc[np.argmax(R[j])] for j in range(R.shape[0])]
        ax.plot(ridge, mlist, '-o', color='white', mec=INK, ms=6, lw=2)
        if float(nz) > 0:
            ax.axvline(np.log10(np.sqrt(2) * float(nz)), color=INK, ls='--', lw=1.4)
            ax.text(np.log10(np.sqrt(2) * float(nz)) - 0.05, mlist[-1] + 0.1, 'noise floor $\\sqrt{2}\\sigma$', ha='right', fontsize=8.8, weight='bold')
        ax.set_xlim(-2.5, 0.5); ax.grid(False)
        ax.set_xlabel('$\\log_{10} r$'); ax.set_ylabel('embedding dimension $m$')
        title(ax, 'abc'[i], f'Slope and $D_2$ rank correlation, $\\sigma$ = {float(nz):g}')
        if i == 2:
            cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label('rank correlation (local slope, $D_2$)', fontsize=9)
    # (d) importance
    ax = fig.add_subplot(gs2[1, 0])
    G = A['group_importance']; tot = np.array([sum(max(G[g][k], 0) for g in G) for k in range(4)])
    names = {'div': 'divergence curves', 'corr_slope': 'GP slopes', 'acf_abs': 'ACF (fixed lags)', 'corr_logC': 'GP sums', 'div_fit': 'divergence slopes',
             'global': 'moments', 'gk_slope': 'GK slopes', 'takens': 'Takens ML', 'ordinal': 'ordinal patterns', 'gk_logT': 'GK integrals',
             'acf_tau': 'ACF (scaled lags)', 'spectral': 'spectrum', 'takens_nan': 'Takens pair counts'}
    Mi = np.array([[100 * max(G[g][k], 0) / tot[k] for k in range(4)] for g in G])
    order = np.argsort(-Mi.sum(1)); Mi = Mi[order]; gl = [names.get(list(G)[i], list(G)[i]) for i in order]
    ax.imshow(Mi, aspect='auto', cmap=LinearSegmentedColormap.from_list('p', ['#fff5f8', '#ff3d6e', '#a1103a']), vmin=0, vmax=70)
    for i in range(Mi.shape[0]):
        for j in range(4):
            if Mi[i, j] >= 5:
                ax.text(j, i, f'{Mi[i, j]:.0f}', ha='center', va='center', fontsize=9, color='white' if Mi[i, j] > 40 else INK)
    ax.set_yticks(range(len(gl))); ax.set_yticklabels(gl, fontsize=9); ax.set_xticks(range(4)); ax.set_xticklabels(['$D_2$', '$D_{\\mathrm{KY}}$', '$\\lambda_1$', '$h$'])
    ax.grid(False); ax.tick_params(length=0)
    title(ax, 'd', 'Indicator-group importance (%)')
    # (e) bias across the dimension range
    ax = fig.add_subplot(gs2[1, 1])
    T = E['main']['dky']['all']
    bins = ['0-2.2', '2.2-2.6', '2.6-3.2', '3.2-4.5', '4.5-99']; bl = ['< 2.2', '2.2–2.6', '2.6–3.2', '3.2–4.5', '≥ 4.5']
    for m in ('KAPPA', 'GP-tuned (to D_KY)', 'Takens-tuned (to D_KY)', 'MiniRocket + ridge', 'InceptionTime-CNN', 'catch22 + GBM', 'training mean'):
        if m in T:
            ys = [T[m]['bias_by_dim'].get(b, np.nan) for b in bins]
            isk = m == 'KAPPA'
            ax.plot(range(5), ys, '-o', color=COL.get(m, '#999'), lw=3 if isk else 1.4, ms=6 if isk else 4, zorder=5 if isk else 3, label=NAME[m],
                    ls='--' if m == 'training mean' else '-')
    ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(range(5)); ax.set_xticklabels(bl, fontsize=9); ax.set_xlabel('reference $D_{\\mathrm{KY}}$')
    ax.set_ylabel('mean signed error of $D_{\\mathrm{KY}}$'); ax.legend(loc='lower left', fontsize=8.2)
    title(ax, 'e', 'Bias of $D_{\\mathrm{KY}}$')
    # (f) ablation and sensitivity
    ax = fig.add_subplot(gs2[1, 2])
    AB = E['ablation']; base = AB['KAPPA (all evidence, GBM, raw heads)']; basep = AB['KAPPA (all evidence, GBM, projected)']
    rows = [('GP curves only', 'GP sums and slopes only'), ('dimension evidence', 'dimension indicators only'), ('dimension + divergence', 'dimension and divergence only'),
            ('w/o divergence', 'without divergence curves'), ('w/o dimension evidence', 'without dimension indicators'), ('generic statistics only', 'generic statistics only'),
            ('Ridge', 'ridge regression'), ('MLP', 'multilayer perceptron'), ('GBM (squared loss)', 'squared-error loss'),
            ('consistency: clipping', 'coordinate clipping'), ('consistency: unweighted projection', 'unit weights')]
    vals, labs = [], []
    for k, l in rows:
        if k in AB:
            b = basep if k.startswith('consistency') else base
            vals.append([100 * (AB[k][t] / b[t] - 1) for t in ('d2', 'dky', 'loglam', 'logh')]); labs.append(l)
    SE = E.get('sensitivity', {})
    if 'reference' in SE:
        b = SE['reference']['mae']
        for k, v in SE.items():
            if k != 'reference':
                short = {'largest embedding dimension 6': 'largest $m$ = 6', 'largest embedding dimension 10': 'largest $m$ = 10',
                         'largest embedding dimension 12': 'largest $m$ = 12', 'delay from mutual information': 'delay from mutual information',
                         'delay doubled': 'delay doubled', 'Theiler window of one period': 'Theiler window of one period'}
                vals.append([100 * (v['mae'][j] / b[j] - 1) for j in range(4)]); labs.append(short.get(k, k))
    Va = np.array(vals)
    ax.imshow(Va, aspect='auto', cmap=LinearSegmentedColormap.from_list('d', ['#ff3d6e', '#ffffff', '#5b5bf0']), vmin=-40, vmax=40)
    for i in range(Va.shape[0]):
        for j in range(4):
            ax.text(j, i, f'{Va[i, j]:+.0f}%' if abs(Va[i, j]) >= 1 else f'{Va[i, j]:+.1f}%', ha='center', va='center', fontsize=8.2)
    nab = sum(1 for k, _ in rows if k in AB)
    ax.axhline(nab - 0.5, color=INK, lw=1.2)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8.4); ax.set_xticks(range(4)); ax.set_xticklabels(['$D_2$', '$D_{\\mathrm{KY}}$', '$\\lambda_1$', '$h$'])
    ax.grid(False); ax.tick_params(length=0)
    title(ax, 'f', 'Ablations and embedding choices, change of MAE', x=-0.62)
    save(fig, 'fig6_mechanism')


# ======================================================================================== Figure 7
def fig7():
    import importlib
    fig = plt.figure(figsize=(16, 8.8))
    gs = fig.add_gridspec(2, 3, wspace=0.36, hspace=0.52)
    MS = E['measured']; LR = E['measured_long']; rec = MS['records']
    names = np.array(rec['name']); Ns = np.array(rec['N']); proj = np.array(rec['proj']); ppp = np.array(rec['ppp'])
    # (a) laser record
    ax = fig.add_subplot(gs[0, 0])
    x = np.load(os.path.join(ROOT, 'data', 'measured', 'santafe_laser.npy'))
    ax.plot(np.arange(1000), x[:1000], color='#7b3fe4', lw=0.8)
    ax.set_xlabel('sample'); ax.set_ylabel('laser intensity (a.u.)'); ax.set_xlim(0, 1000)
    title(ax, 'a', 'Far-infrared NH$_3$ laser, measured record')
    # (b) laser estimates against the long-record analysis
    ax = fig.add_subplot(gs[0, 1])
    L = LR['laser']; lam_long = [np.mean(list(L['lam_rosenstein'].values())), np.mean(list(L['lam_kantz'].values()))]
    cats = ['$D_2$', '$D_{\\mathrm{KY}}$', '$\\lambda_1$ per sample', '$h$ per sample']
    sel = names == 'laser'
    vals = np.c_[proj[sel, 0], proj[sel, 1], np.exp(proj[sel, 2]), np.exp(proj[sel, 3])]
    for j in range(4):
        v = vals[:, j]; sc = 1 if j < 2 else 10
        ax.errorbar(j - 0.12, sc * v.mean(), yerr=sc * v.std(), fmt='o', color=KC, ms=8, capsize=3, lw=1.6, zorder=4)
    cm_ = {'Tuned GP': (0, 1), 'Tuned Takens ML': (0, 1), 'Tuned GP (D_KY)': (1, 1), 'Tuned Rosenstein': (2, 10), 'Tuned Kantz': (2, 10), 'Tuned Rosenstein (h)': (3, 10)}
    for k, (j, sc) in cm_.items():
        v = np.array(rec[k])[sel]
        if 'Rosenstein' in k or 'Kantz' in k:
            v = np.exp(v)
        ax.errorbar(j + 0.12, sc * np.nanmean(v), yerr=sc * np.nanstd(v), fmt='s', color='#2f6fde' if 'GP' in k or 'Rosenstein' in k else '#0e9aa7', ms=6, capsize=3, lw=1.2, zorder=3)
    ax.scatter([0], [L['d2']], marker='D', s=70, color=INK, zorder=5)
    ax.scatter([2], [10 * np.mean(lam_long)], marker='D', s=70, color=INK, zorder=5)
    ax.errorbar([], [], fmt='o', color=KC, label='KAPPA, short records'); ax.errorbar([], [], fmt='s', color='#2f6fde', label='tuned GP or Rosenstein, short records'); ax.errorbar([], [], fmt='s', color='#0e9aa7', label='tuned Takens ML or Kantz, short records')
    ax.scatter([], [], marker='D', color=INK, label='full record (10,093 samples)')
    ax.set_xticks(range(4)); ax.set_xticklabels(['$D_2$', '$D_{\\mathrm{KY}}$', '$10\\,\\lambda_1\\Delta t$', '$10\\,h\\Delta t$'])
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.36), fontsize=8.0); ax.set_ylabel('estimate'); ax.set_ylim(0, 3.7)
    title(ax, 'b', 'Laser invariants from short records')
    # (c) electronic oscillators: short-record estimates against full-record values
    ax = fig.add_subplot(gs[0, 2])
    er = np.char.startswith(names.astype(str), 'erossler') & (Ns == 2000)
    xs_, yk, yg = [], [], []
    for i in np.where(er)[0]:
        n = names[i]
        xs_.append(LR[n]['d2']); yk.append(proj[i, 0]); yg.append(rec['Tuned GP'][i])
    ax.scatter(xs_, yk, s=26, color=KC, ec='white', lw=0.4, label='KAPPA', zorder=3)
    ax.scatter(xs_, yg, s=22, marker='s', color='#2f6fde', alpha=0.7, label='Tuned GP', zorder=2)
    lo, hi = min(min(xs_), min(yk), np.nanmin(yg)) - 0.1, max(max(xs_), max(yk), np.nanmax(yg)) + 0.1
    ax.plot([lo, hi], [lo, hi], ls='--', color=INK, lw=1); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('$D_2$ of the full record (30,000 samples)'); ax.set_ylabel('$D_2$ from 2000 samples'); ax.legend(loc='upper left', fontsize=8.6)
    title(ax, 'c', 'Electronic Rössler oscillators')
    # (d), (e) coupled Roessler pair
    SW = E['sweep']; keys = sorted(SW, key=lambda k: SW[k]['eps'])
    eps = np.array([SW[k]['eps'] for k in keys]); chaotic = np.array([SW[k]['chaotic'] for k in keys])
    dky = np.array([SW[k]['dky'] for k in keys]); p = np.array([SW[k]['p'] for k in keys])
    def shade(ax):
        for a_, b_ in zip(eps[~chaotic] - 0.005, eps[~chaotic] + 0.005):
            ax.axvspan(a_, b_, color='#eceef5', lw=0, zorder=0)
    est = lambda cond, key: np.array([SW[k]['est'][cond][key] for k in keys])
    ax = fig.add_subplot(gs[1, 0]); shade(ax)
    ax.plot(eps, np.where(chaotic, dky, np.nan), '-', color=INK, lw=2, label='reference')
    ax.plot(eps[chaotic], est('sum|0.00|2000', 'dky')[chaotic], 'o', color=KC, ms=6, label='KAPPA, $x_1 + x_2$, $\\sigma$ = 0')
    ax.plot(eps[chaotic], est('sum|0.10|2000', 'dky')[chaotic], 'o', color='#ff9bb3', ms=5, label='KAPPA, $x_1 + x_2$, $\\sigma$ = 0.1')
    ax.plot(eps[chaotic], est('0.00|2000', 'dky')[chaotic], 'o', mfc='white', mec='#64748b', ms=5, label='KAPPA, $x_1$, $\\sigma$ = 0')
    ax.set_ylim(1.8, 4.4)
    ax.set_xlabel('coupling strength $\\varepsilon$'); ax.set_ylabel('$D_{\\mathrm{KY}}$'); ax.legend(loc='upper right', fontsize=8.4)
    title(ax, 'd', 'Coupled Rössler pair, Kaplan–Yorke dimension')
    ax = fig.add_subplot(gs[1, 1]); shade(ax)
    ax.step(eps, np.where(chaotic, (p >= 2).astype(float), np.nan), where='mid', color=INK, lw=2, label='reference')
    ax.plot(eps[chaotic], est('sum|0.00|2000', 'detected')[chaotic], 'o', color=KC, ms=6, label='KAPPA, $\\sigma$ = 0')
    ax.plot(eps[chaotic], est('sum|0.10|2000', 'detected')[chaotic], 'o', color='#ff9bb3', ms=5, label='KAPPA, $\\sigma$ = 0.1')
    ax.plot(eps[chaotic], (est('sum|0.00|2000', 'eck_npos') >= 2)[chaotic].astype(float) + 0.03, 's', color='#64748b', ms=4.5, label='Eckmann spectrum, $\\sigma$ = 0')
    ax.set_ylim(-0.08, 1.12); ax.set_xlabel('coupling strength $\\varepsilon$'); ax.set_ylabel('share of records with $h > \\lambda_1$')
    ax.legend(loc='center right', bbox_to_anchor=(1.02, 0.5), fontsize=8.2, handlelength=1.2, borderaxespad=0.2)
    title(ax, 'e', 'Several positive exponents, $x_1 + x_2$')
    # (f) reliability: error against the estimated Kaplan-Yorke dimension and the distance moved
    ax = fig.add_subplot(gs[1, 2])
    B = E['reliability']['dky_bins']; M = E['reliability']['moved_bins']
    cols4 = [KC, '#7b3fe4', '#2f6fde', '#0e9aa7']; w = 0.19
    labs = ['[2, 2.5)', '[2.5, 3)', '[3, 4)', '$\\geq$ 4']
    for k, t in enumerate(('d2', 'dky', 'loglam', 'logh')):
        ax.bar(np.arange(4) + (k - 1.5) * w, [b['mae'][k] for b in B], w, color=cols4[k], label=TLAB[t])
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{l}\n{100 * b['share']:.0f}%" for l, b in zip(labs, B)], fontsize=8.8)
    ax.set_xlabel('estimated $D_{\\mathrm{KY}}$ (share of records)'); ax.set_ylabel('MAE of KAPPA'); ax.legend(loc='upper left', fontsize=8.6, ncol=2)
    ax.grid(axis='x', visible=False)
    title(ax, 'f', 'Error against the estimated dimension')
    save(fig, 'fig7_measured')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'fig7']
    for f in todo:
        globals()[f]()
