"""Classical estimators computed from the shared evidence arrays (vectorised over windows).

Every function returns a matrix of candidate estimates, one column per hyper-parameter setting, so that
"tuned" variants can pick their setting on training systems only (per noise level and length).
"""
import numpy as np
from evidence import EDGES, M_LIST, GK_H, TK_R0, DIV_M, K_DIV

NB = len(EDGES)


def gp_grid(slope):
    """slope: (n, n_m, n_edges). Columns: mean local slope over [lo, lo+w) for every m, lo, w."""
    cols, meta = [], []
    for mi, m in enumerate(M_LIST):
        cs = np.concatenate([np.zeros((slope.shape[0], 1)), np.cumsum(slope[:, mi, :], 1)], 1)
        for w in (6, 10, 14, 20):
            for lo in range(10, 72 - w, 2):
                cols.append((cs[:, lo + w] - cs[:, lo]) / w)
                meta.append((m, EDGES[lo], EDGES[lo + w]))
    return np.stack(cols, 1), meta


def gp_plateau(slope, logC, npairs, ms=(6, 7, 8), w=12):
    """Unsupervised plateau search: flattest 0.6-decade window with >= 100 pairs and C <= 0.1, per m."""
    n = slope.shape[0]
    out = np.full(n, np.nan)
    for i in range(n):
        vals = []
        for m in ms:
            mi = M_LIST.index(m)
            ok = (logC[i, mi] >= np.log10(100.0 / npairs[i, mi])) & (logC[i, mi] <= -1.0)
            idx = np.where(ok)[0]
            best = None
            for lo in range(len(EDGES) - w):
                if ok[lo] and ok[lo + w - 1] and ok[lo:lo + w].all():
                    seg = slope[i, mi, lo:lo + w]
                    sd = seg.std()
                    if best is None or sd < best[0]:
                        best = (sd, seg.mean())
            if best is None and len(idx):
                best = (0, slope[i, mi, idx].mean())
            if best is not None:
                vals.append(best[1])
        out[i] = np.median(vals) if vals else np.nan
    return out


def takens_grid(tk):
    """tk: (n, n_m, n_r0) Takens ML estimates."""
    cols, meta = [], []
    for mi, m in enumerate(M_LIST):
        for ri, r0 in enumerate(TK_R0):
            cols.append(tk[:, mi, ri]); meta.append((m, r0))
    return np.stack(cols, 1), meta


def diks_fit(glt, npairs, hmax_list=(9, 11, 13, 15), ms=(3, 4, 5, 6, 7, 8)):
    """Gaussian-kernel correlation integral fit (Diks 1996) by profiling the noise level sigma.
    ln T_m(h) = a - m k + m ln h + (D - m)/2 ln(h^2 + sigma^2); linear in (a, k, D) for fixed sigma.
    Returns (n, len(hmax_list)) dimension estimates and the fitted sigma for the widest range."""
    sig_grid = 10 ** np.linspace(-3, 0.3, 45)
    lh = np.log(GK_H)
    n = glt.shape[0]
    out = np.full((n, len(hmax_list)), np.nan); sig_out = np.full(n, np.nan)
    midx = [M_LIST.index(m) for m in ms]
    mm = np.array(ms, float)
    for i in range(n):
        for j, hm in enumerate(hmax_list):
            Y = glt[i][midx][:, :hm + 1]
            floor = np.log(20.0 / npairs[i][midx])[:, None]
            ok = Y > floor
            if ok.sum() < 8:
                continue
            Mg = np.repeat(mm[:, None], hm + 1, 1)[ok]; Lh = np.repeat(lh[None, :hm + 1], len(ms), 0)[ok]; y = Y[ok]
            best = None
            for sg in sig_grid:
                q = np.log(np.exp(2 * Lh) + sg ** 2)
                z = y - Mg * Lh + 0.5 * Mg * q
                A = np.stack([np.ones_like(z), -Mg, 0.5 * q], 1)
                coef, res, *_ = np.linalg.lstsq(A, z, rcond=None)
                rss = ((A @ coef - z) ** 2).sum()
                if best is None or rss < best[0]:
                    best = (rss, coef[2], sg)
            out[i, j] = best[1]
            if j == len(hmax_list) - 1:
                sig_out[i] = best[2]
    return out, sig_out


def rosenstein_grid(div):
    """div: (n, 3, K+1) mean log-distance curves. Columns: slope over [a, b] for each m."""
    cols, meta = [], []
    for mi, m in enumerate(DIV_M):
        for a in (0, 1, 2, 3, 5, 8):
            for b in range(a + 3, K_DIV + 1, 2):
                cols.append((div[:, mi, b] - div[:, mi, a]) / (b - a)); meta.append((m, a, b))
    return np.stack(cols, 1), meta


def kantz_grid(S):
    """S: (n, 3, 3, K+1) Kantz curves for m in {3, 5, 7} and three radii. Columns: slope over [a, b]."""
    cols, meta = [], []
    for mi in range(S.shape[1]):
        for ei in range(S.shape[2]):
            for a in (0, 1, 2, 3, 5, 8):
                for b in range(a + 3, K_DIV + 1, 2):
                    cols.append((S[:, mi, ei, b] - S[:, mi, ei, a]) / (b - a)); meta.append((mi, ei, a, b))
    return np.stack(cols, 1), meta


def tune_select(cand, y, train, cells, transform=None):
    """Pick, for each cell (noise, length), the candidate column with the lowest training MAE.
    cand: (n, c) candidate estimates; y: (n,) targets; train: bool mask; cells: (n,) cell ids."""
    pred = np.full(len(y), np.nan); chosen = {}
    for c in np.unique(cells):
        tr = train & (cells == c)
        C = cand[tr]
        err = np.abs(C - y[tr][:, None])
        err = np.where(np.isfinite(err), err, 10.0)
        k = int(np.argmin(err.mean(0)))
        chosen[c] = k
        te = (~train) & (cells == c)
        pred[te] = cand[te, k]
    return pred, chosen
