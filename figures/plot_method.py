"""Figure 1: overview of KAPPA (schematic; curves are drawn from a simulated Lorenz record)."""
import numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({'font.family': 'Inter', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic',
                     'mathtext.bf': 'Inter:bold', 'mathtext.cal': 'Inter:italic', 'mathtext.sf': 'Inter', 'font.size': 9})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig1_method.pdf')
INK = '#22223b'
PAN = [('#6c63ff', '#efeeff'), ('#8a5cf6', '#f3efff'), ('#b44fd6', '#faf0ff'), ('#e2477d', '#fff0f5'), ('#f2763a', '#fff4ec')]


def lorenz(n=6000, dt=0.01, seed=0):
    x = np.array([1.0, 1.0, 20.0]); out = np.empty((n, 3))
    f = lambda v: np.array([10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]])
    for _ in range(2000):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3); x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    for i in range(n):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3); x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = x
    return out


def panel(fig, x0, w, k, title):
    c, bg = PAN[k]
    ax = fig.add_axes([x0, 0.04, w, 0.92]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle='round,pad=0,rounding_size=0.035', fc=bg, ec=c, lw=1.4, transform=ax.transAxes))
    ax.add_patch(plt.Circle((0.085, 0.92), 0.042, color=c, transform=ax.transAxes))
    ax.text(0.085, 0.918, str(k + 1), color='white', ha='center', va='center', fontsize=10, weight='bold', transform=ax.transAxes)
    ax.text(0.16, 0.92, title, color=INK, ha='left', va='center', fontsize=11.5, weight='bold', transform=ax.transAxes)
    ax.plot([0.06, 0.94], [0.865, 0.865], color=c, lw=0.8, alpha=0.5, transform=ax.transAxes)
    return ax, c


def chip(ax, x, y, text, c, w=None, fs=8.6):
    t = ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=INK, weight='semibold', transform=ax.transAxes, zorder=5,
                bbox=dict(boxstyle='round,pad=0.32,rounding_size=0.6', fc='white', ec=c, lw=1.0))
    return t


def arrow(fig, x, c):
    ax = fig.add_axes([x, 0.44, 0.012, 0.12]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(Polygon([[0, 0.15], [1, 0.5], [0, 0.85], [0.35, 0.5]], color=c))


def main():
    rng = np.random.default_rng(3)
    L = lorenz()
    s = L[::3, 0]; s = (s - s.mean()) / s.std()
    fig = plt.figure(figsize=(15.0, 4.9))
    W = [0.135, 0.15, 0.215, 0.165, 0.235]; gap = 0.0235
    xs = [0.004]
    for w in W[:-1]:
        xs.append(xs[-1] + w + gap)
    titles = ['Observation', 'Embedding', 'Dynamical indicators $E(s)$', 'Amortization', 'Projection']
    axes = [panel(fig, x, w, k, t) for k, (x, w, t) in enumerate(zip(xs, W, titles))]
    for k in range(4):
        arrow(fig, xs[k] + W[k] + 0.006, PAN[k + 1][0])

    # 1 observation
    ax, c = axes[0]
    sub = fig.add_axes([xs[0] + 0.012, 0.56, W[0] - 0.024, 0.27]); sub.axis('off')
    y = s[400:800] + 0.25 * rng.normal(size=400)
    sub.plot(y, color='#6c63ff', lw=1.1)
    sub.annotate('', xy=(1.0, -0.02), xytext=(0, -0.02), xycoords='axes fraction', arrowprops=dict(arrowstyle='->', color=INK, lw=0.8))
    sub.text(1.0, -0.12, '$t$', transform=sub.transAxes, ha='right', fontsize=9, color=INK)
    ax.text(0.5, 0.47, r'$s_t = \psi(\mathbf{x}_t) + \eta_t$', ha='center', fontsize=13, color=INK, transform=ax.transAxes)
    for x, t in ((0.22, 'short'), (0.51, 'noisy'), (0.79, 'scalar')):
        chip(ax, x, 0.37, t, c)
    ax.text(0.5, 0.17, 'unknown flow $\\mathbf{x}_t$,\nobservable $\\psi$,\nand noise $\\eta_t$', ha='center', va='center', fontsize=9.2, color=INK, transform=ax.transAxes, linespacing=1.35)
    ax.text(0.5, 0.045, 'normalized record', ha='center', fontsize=9.2, style='italic', color=INK, transform=ax.transAxes)

    # 2 embedding
    ax, c = axes[1]
    ax.text(0.5, 0.825, 'one card per $m$ = 2, ..., 8', ha='center', fontsize=9.3, color=c, transform=ax.transAxes)
    for j, off in enumerate((0.06, 0.03, 0.0)):
        card = fig.add_axes([xs[1] + 0.03 + off * W[1], 0.50 + off * 0.5, W[1] * 0.62, 0.24])
        card.set_xticks([]); card.set_yticks([])
        for sp in card.spines.values():
            sp.set_color(c); sp.set_linewidth(0.9)
        card.set_facecolor('white')
        if j == 2:
            tau = 6
            card.plot(s[:-tau][:1500], s[tau:][:1500], color='#8a5cf6', lw=0.45)
    ax.text(0.5, 0.42, r'$\mathbf{v}^{(m)}_i = (s_i, \ldots, s_{i+(m-1)\tau})$', ha='center', fontsize=10, color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.315, 'incremental in $m$:', ha='center', fontsize=9.3, color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.235, r'$m\,d_m^2 = (m-1)\,d_{m-1}^2$', ha='center', fontsize=9.8, color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.165, r'$+\,(\Delta s_{(m-1)\tau})^2$', ha='center', fontsize=9.8, color=INK, transform=ax.transAxes)
    chip(ax, 0.5, 0.06, 'Theiler window', c, fs=9.5)

    # 3 dynamical indicators
    ax, c = axes[2]
    cm = LinearSegmentedColormap.from_list('pp', ['#6c63ff', '#b44fd6', '#ff3d6e'])
    boxes = [(0.045, 0.51, 'Local slopes'), (0.525, 0.51, 'Gaussian kernel'), (0.045, 0.145, 'Takens ML'), (0.525, 0.145, 'Divergence')]
    xx = np.linspace(0, 1, 80)
    for bi, (bx, by, lab) in enumerate(boxes):
        ax.text(bx + 0.005, by + 0.285, lab, fontsize=9.6, weight='bold', color=INK, transform=ax.transAxes)
        sub = fig.add_axes([xs[2] + W[2] * (bx + 0.01), 0.04 + 0.92 * by, W[2] * 0.43, 0.92 * 0.255])
        sub.set_xticks([]); sub.set_yticks([])
        for sp in sub.spines.values():
            sp.set_color('#d6cde6'); sp.set_linewidth(0.8)
        if bi == 0:
            Z = np.array([[np.exp(-((x - 0.45 + 0.04 * m) / 0.2) ** 2) for x in xx] for m in range(7)])
            sub.imshow(Z, aspect='auto', origin='lower', cmap=LinearSegmentedColormap.from_list('a', ['#efeeff', '#b44fd6', '#ff3d6e']), alpha=0.85)
            sub.text(0.04, 0.9, 'noise\nfloor', transform=sub.transAxes, fontsize=8.2, weight='bold', color=INK, va='top')
            sub.text(0.96, 0.9, 'finite\nsize', transform=sub.transAxes, fontsize=8.2, weight='bold', color=INK, va='top', ha='right')
            sub.text(0.62, 0.5, 'scaling', transform=sub.transAxes, fontsize=8.2, weight='bold', color='#b44fd6', va='center', ha='center')
            sub.text(0.04, 0.07, r'$m\uparrow$', transform=sub.transAxes, fontsize=8)
            sub.text(0.96, 0.07, r'$\log r\rightarrow$', transform=sub.transAxes, fontsize=8, ha='right')
        else:
            for m in range(7):
                col = cm(m / 6)
                if bi == 1:
                    y = (m + 2) * 0.25 * xx + 0.4 * np.log1p(4 * xx) - 0.05 * m
                elif bi == 2:
                    y = 1.3 * np.exp(-5 * xx) * (1 + 0.3 * m) + 0.12 + 0.01 * m * np.sin(9 * xx)
                else:
                    y = (0.6 + 0.08 * m) * (1 - np.exp(-3 * xx)) + 0.15 * xx
                sub.plot(xx, y, color=col, lw=1.4)
            if bi == 2:
                sub.axhline(0.12, color=INK, ls='--', lw=0.7)
            lab2 = {1: r'$\log\varepsilon\rightarrow$', 2: r'$\log r_0\rightarrow$', 3: r'steps $k\rightarrow$'}[bi]
            sub.text(0.96, 0.07 if bi != 2 else 0.85, lab2, transform=sub.transAxes, fontsize=8, ha='right')
    for x, t in ((0.15, 'ordinal'), (0.4, 'spectral'), (0.62, 'ACF'), (0.84, 'moments')):
        chip(ax, x, 0.06, t, c)

    # 4 amortization
    ax, c = axes[3]
    ax.text(0.5, 0.81, 'chaotic-flow library', ha='center', fontsize=9.5, style='italic', color=INK, transform=ax.transAxes)
    for j in range(4):
        th = fig.add_axes([xs[3] + W[3] * (0.06 + 0.225 * j), 0.66, W[3] * 0.2, 0.11]); th.set_xticks([]); th.set_yticks([])
        th.set_facecolor('#fff0f5')
        for sp in th.spines.values():
            sp.set_color('#f3a6c0'); sp.set_linewidth(0.8)
        if j == 0:
            th.plot(L[:3000, 0], L[:3000, 2], color='#e2477d', lw=0.3)
        elif j == 1:
            t = np.linspace(0, 60, 3000); th.plot(np.cos(t) * (1 + 0.3 * np.sin(0.37 * t)), np.sin(t) * (1 + 0.3 * np.cos(0.21 * t)), color='#e2477d', lw=0.3)
        elif j == 2:
            t = np.linspace(0, 40, 3000); th.plot(np.sin(2 * t) + 0.5 * np.sin(3.1 * t), np.cos(1.3 * t) + 0.4 * np.sin(t), color='#e2477d', lw=0.3)
        else:
            th.plot(L[:3000, 1], L[:3000, 0], color='#e2477d', lw=0.3)
    ax.annotate('', xy=(0.13, 0.55), xytext=(0.13, 0.64), xycoords='axes fraction', arrowprops=dict(arrowstyle='->', color=c, lw=1.3))
    ax.text(0.19, 0.595, 'trained once', fontsize=9.3, color=INK, transform=ax.transAxes, va='center')
    for j, lab in enumerate([r'$g_{D_2}$', r'$g_{D_{\mathrm{KY}}}$', r'$g_{\lambda_1}$', r'$g_h$']):
        bx, by = 0.06 + 0.46 * (j % 2), 0.4 - 0.135 * (j // 2)
        ax.add_patch(FancyBboxPatch((bx, by), 0.42, 0.105, boxstyle='round,pad=0,rounding_size=0.03', fc='white', ec=c, lw=1.0, transform=ax.transAxes))
        for q, (dx, dy) in enumerate(((0.06, 0.07), (0.035, 0.03), (0.085, 0.03))):
            ax.add_patch(plt.Circle((bx + dx, by + dy), 0.014, fc='none', ec=c, lw=0.9, transform=ax.transAxes))
        ax.plot([bx + 0.06, bx + 0.035], [by + 0.07, by + 0.03], color=c, lw=0.8, transform=ax.transAxes)
        ax.plot([bx + 0.06, bx + 0.085], [by + 0.07, by + 0.03], color=c, lw=0.8, transform=ax.transAxes)
        ax.text(bx + 0.27, by + 0.052, lab, fontsize=12, ha='center', va='center', color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.17, r'$\hat{\boldsymbol{\theta}} = g\,(E(s))$', ha='center', fontsize=13, color=INK, transform=ax.transAxes)
    chip(ax, 0.5, 0.06, 'single evaluation', c, fs=9.5)

    # 5 projection
    ax, c = axes[4]
    a1 = fig.add_axes([xs[4] + W[4] * 0.12, 0.53, W[4] * 0.42, 0.3])
    a1.set_xlim(1.6, 3.6); a1.set_ylim(1.6, 3.6)
    a1.fill_between([1.6, 3.6], [2, 2], [3.6, 3.6], color='#ffd6e0', alpha=0.6, zorder=0)
    a1.fill_between([1.6, 3.6], [1.6, 3.6], [1.6, 1.6], color='white', zorder=1)
    a1.plot([1.6, 3.6], [1.6, 3.6], ls='--', color='#e2477d', lw=1.0); a1.axhline(2, ls='--', color='#e2477d', lw=1.0)
    a1.text(1.75, 3.25, r'$\mathcal{C}$', fontsize=15, color='#b0133e', style='italic')
    th, tt, ts = np.array([3.0, 2.45]), np.array([2.73, 2.73]), np.array([2.3, 3.2])
    a1.scatter(*ts, marker='*', s=150, color='#f5b82e', ec=INK, lw=0.6, zorder=4); a1.text(ts[0] - 0.05, ts[1] + 0.12, r'$\theta^\star$', fontsize=11)
    a1.scatter(*th, s=55, fc='white', ec='#6c63ff', lw=1.6, zorder=4); a1.text(th[0] + 0.1, th[1] - 0.12, r'$\hat\theta$', fontsize=11, color='#6c63ff')
    a1.scatter(*tt, s=55, color='#e2477d', zorder=4); a1.text(tt[0] - 0.35, tt[1] + 0.02, r'$\tilde\theta$', fontsize=11, color='#e2477d')
    a1.annotate('', xy=tt, xytext=th, arrowprops=dict(arrowstyle='->', color='#e2477d', lw=1.3))
    a1.set_xlabel('$D_2$', fontsize=10, labelpad=0); a1.set_ylabel(r'$D_{\mathrm{KY}}$', fontsize=10, labelpad=0)
    a1.set_xticks([2, 3]); a1.set_yticks([2, 3]); a1.tick_params(labelsize=8, length=2)
    a2 = fig.add_axes([xs[4] + W[4] * 0.64, 0.53, W[4] * 0.32, 0.3])
    a2.set_xlim(1.6, 4.9); a2.set_ylim(-0.25, 1.35)
    cols = ['#e2477d', '#f2763a', '#f5b82e']
    for p in (1, 2, 3):
        a2.fill_between([p + 1, 4.9], [0, 0], [np.log(p), np.log(p)] if p > 1 else [0.02, 0.02], color=cols[p - 1], alpha=0.35, lw=0)
        a2.plot([p + 1, 4.9], [np.log(p)] * 2, color=cols[p - 1], lw=1.6)
        a2.plot([p + 1, p + 1], [0, np.log(p)], color=cols[p - 1], lw=1.6)
        a2.text(p + 1.08, np.log(p) + 0.07 if p > 1 else 0.07, r'$\mathcal{C}_%d$' % p, fontsize=10, color=cols[p - 1], weight='bold')
    a2.set_xlabel(r'$D_{\mathrm{KY}}$', fontsize=10, labelpad=0); a2.set_ylabel(r'$\log h/\lambda_1$', fontsize=10, labelpad=0)
    a2.set_xticks([2, 3, 4]); a2.set_yticks([0, np.log(2), np.log(3)]); a2.set_yticklabels(['0', 'log 2', 'log 3']); a2.tick_params(labelsize=7.5, length=2)
    ax.text(0.5, 0.405, r'$\tilde{\boldsymbol{\theta}} = \arg\min_{\boldsymbol{\theta}\in\mathcal{C}}\,\|\boldsymbol{\theta}-\hat{\boldsymbol{\theta}}\|_W^2$', ha='center', fontsize=11, color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.31, r'$\mathcal{C} = \bigcup_p \mathcal{C}_p$, one convex piece for each', ha='center', fontsize=9.5, color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.245, r'number $p$ of positive exponents', ha='center', fontsize=9.5, color=INK, transform=ax.transAxes)
    for x, y, t in ((0.24, 0.15, r'$D_2 \leq D_{\mathrm{KY}}$'), (0.72, 0.15, r'$D_{\mathrm{KY}} \geq 2$'),
                    (0.24, 0.06, r'$\lambda_1 \leq h \leq p\,\lambda_1$'), (0.72, 0.06, r'$D_{\mathrm{KY}} \geq p+1$')):
        t_ = ax.text(x, y, t, ha='center', va='center', fontsize=9.6, color=INK, transform=ax.transAxes,
                     bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.6', fc='#ffe4d4', ec=c, lw=1.0))
    fig.savefig(OUT, bbox_inches='tight', pad_inches=0.02)
    print('saved', OUT)


if __name__ == '__main__':
    main()
