"""Physics evidence extracted from one short scalar window (shared by KAPPA and the classical estimators).

All quantities are computed from one pass over incremental delay-embedding distance matrices:
  * correlation sums C_m(r) and local slopes d log C_m / d log r          (Grassberger-Procaccia)
  * Takens maximum-likelihood dimension D_T(m, r0)                         (Takens 1985)
  * Gaussian-kernel correlation integrals T_m(h) and their log-slopes      (Diks 1996)
  * nearest-neighbour divergence curves for m in {3, 5, 7}                 (Rosenstein 1993)
  * ordinal-pattern entropies, spectral and autocorrelation summaries
Embedding distances are Euclidean, divided by sqrt(m); a Theiler window of max(2 tau, 10) samples is
excluded. Windows are z-scored after the measurement noise is added.
"""
import numpy as np
from math import factorial
from scipy.signal import welch

M_LIST = (2, 3, 4, 5, 6, 7, 8)
DIV_M = (3, 5, 7)
K_DIV = 40
EDGES = np.arange(-3.0, 1.0001, 0.05)                 # log10 distance bin edges (fine grid)
CENT = 0.5 * (EDGES[1:] + EDGES[:-1])
R_IDX = np.arange(16, 71, 2) // 1                    # 28 radii on the fine grid: 10^-2.2 .. 10^0.5
R_LOG = EDGES[R_IDX]
TK_R0 = EDGES[np.arange(24, 71, 4)]                   # 12 Takens cut-offs 10^-1.8 .. 10^0.5
GK_H = 10 ** np.linspace(-1.8, 0.3, 16)               # Gaussian-kernel bandwidths
MAX_ROWS = 2000
THEILER = lambda tau: max(2 * tau, 10)               # Theiler window in samples (rule used throughout the paper)


def acf(s, maxlag):
    s = s - s.mean()
    f = np.fft.rfft(s, n=2 * len(s))
    a = np.fft.irfft(f * np.conj(f))[:maxlag + 1]
    return a / a[0]


def choose_tau(s):
    a = acf(s, min(len(s) // 4, 400))
    below = np.where(a < 1 / np.e)[0]
    return int(np.clip(below[0] if len(below) else 10, 1, max(1, len(s) // 40)))


TAU_RULE = lambda s: choose_tau(s)                   # delay rule (first lag with autocorrelation below 1/e)


def perm_entropy(s, order, delay):
    L = len(s) - (order - 1) * delay
    V = np.stack([s[k * delay:k * delay + L] for k in range(order)], 1)
    pat = np.argsort(V, 1, kind='stable')
    keys = (pat * (order ** np.arange(order))).sum(1)
    _, c = np.unique(keys, return_counts=True)
    p = c / c.sum()
    return -(p * np.log(p)).sum() / np.log(factorial(order)), len(c) / factorial(order)


def distance_stats(s, tau, rng):
    """Histograms of log10 embedding distances for every m, plus divergence curves."""
    N = len(s)
    W = THEILER(tau)
    Lmax = N - (max(M_LIST) - 1) * tau
    rows = np.arange(N - tau)                                        # rows usable for m >= 2
    if len(rows) > MAX_ROWS:
        rows = np.sort(rng.choice(rows, MAX_ROWS, replace=False))
    hist, npairs, div = {}, {}, {}
    D2 = np.zeros((len(rows), N), dtype=np.float32)
    s32 = s.astype(np.float32)
    for m in range(1, max(M_LIST) + 1):
        L = N - (m - 1) * tau
        sh = (m - 1) * tau
        cols = s32[sh:sh + L]
        r_ok = rows < L
        D2[r_ok, :L] += (s32[rows[r_ok] + sh][:, None] - cols[None, :]) ** 2
        if m not in M_LIST:
            continue
        rr = rows[r_ok]
        Dm = D2[r_ok, :L]
        mask = (np.arange(L)[None, :] - rr[:, None]) > W             # upper triangle beyond Theiler window
        d = Dm[mask] / m
        lg = 0.5 * np.log10(d.astype(np.float64) + 1e-30)
        h = np.bincount(np.clip(np.searchsorted(EDGES, lg), 0, len(EDGES)), minlength=len(EDGES) + 1)
        hist[m] = h.astype(np.float64); npairs[m] = d.size
        if m in DIV_M:
            Lr = L - K_DIV
            sel = rr < Lr
            ri = rr[sel]
            Dn = Dm[sel][:, :Lr].copy()
            Dn[np.abs(np.arange(Lr)[None, :] - ri[:, None]) <= W] = np.inf
            Dn[Dn <= 0] = np.inf
            nb = Dn.argmin(1)
            ok = np.isfinite(Dn[np.arange(len(ri)), nb])
            ri, nb = ri[ok], nb[ok]
            # distances along the pair (i + k, j + k) for k = 0..K
            curve = np.empty(K_DIV + 1)
            for k in range(K_DIV + 1):
                a = s[(ri + k)[:, None] + tau * np.arange(m)[None, :]]
                b = s[(nb + k)[:, None] + tau * np.arange(m)[None, :]]
                dk = np.sqrt(((a - b) ** 2).sum(1) / m)
                curve[k] = np.mean(np.log(dk + 1e-12))
            div[m] = curve
    return hist, npairs, div


def corr_from_hist(h, n):
    cum = np.cumsum(h)[:-1]                       # pairs with log10 d < EDGES[k]
    C = cum / n
    logC = np.log10(np.maximum(C, 1.0 / n))
    slope = np.gradient(logC, EDGES)
    slope = np.convolve(np.pad(slope, 1, mode='edge'), np.ones(3) / 3, mode='valid')
    return C, logC, slope


def takens(h, n):
    out = []
    cnt = np.cumsum(h[1:-1]); sm = np.cumsum(h[1:-1] * CENT)
    for r0 in TK_R0:
        k = np.searchsorted(EDGES, r0) - 1
        c = cnt[k]
        if c < 20:
            out.append(np.nan); continue
        mean_log = sm[k] / c - r0                 # mean log10(d / r0) over d < r0
        out.append(-1.0 / (np.log(10) * mean_log))
    return np.array(out)


def gauss_kernel(h, n):
    d = 10 ** CENT
    T = np.array([(h[1:-1] * np.exp(-d ** 2 / (4 * hh ** 2))).sum() for hh in GK_H]) / n
    T = np.maximum(T, 1.0 / n)
    lt = np.log(T)
    return lt, np.gradient(lt, np.log(GK_H))


def evidence(x, seed=0):
    """Return (feature vector, auxiliary dict for classical estimators)."""
    s = np.asarray(x, float)
    s = (s - s.mean()) / (s.std() + 1e-12)
    rng = np.random.default_rng(seed)
    tau = TAU_RULE(s)
    hist, npairs, div = distance_stats(s, tau, rng)
    logC, slope, tk, glt, gsl = [], [], [], [], []
    for m in M_LIST:
        C, lc, sl = corr_from_hist(hist[m], npairs[m])
        logC.append(lc); slope.append(sl)
        tk.append(takens(hist[m], npairs[m]))
        a, b = gauss_kernel(hist[m], npairs[m]); glt.append(a); gsl.append(b)
    logC, slope, tk, glt, gsl = map(np.array, (logC, slope, tk, glt, gsl))
    dv = np.array([div[m] - div[m][0] for m in DIV_M])
    dv_fit = []
    for (a, b) in [(1, 5), (2, 10), (3, 15), (5, 25), (8, 40)]:
        dv_fit.append((dv[:, b] - dv[:, a]) / (b - a))
    dv_fit = np.array(dv_fit).T                                       # 3 x 5
    pe = []
    for o in (3, 4, 5, 6):
        e1, f1 = perm_entropy(s, o, 1); e2, f2 = perm_entropy(s, o, tau)
        pe += [e1, e2, f1, f2]
    nper = min(512, len(s) // 2)
    f, P = welch(s, nperseg=nper)
    P = P / P.sum()
    k0 = np.argmax(P[1:]) + 1; f0 = f[k0]
    oct_edges = f0 * 2.0 ** np.arange(-3, 6)
    bands = np.array([P[(f >= oct_edges[i]) & (f < oct_edges[i + 1])].sum() for i in range(len(oct_edges) - 1)])
    sent = -(P * np.log(P + 1e-16)).sum() / np.log(len(P))
    hf = P[f > 0.8 * f.max()].mean() / P.mean()
    flat = np.exp(np.mean(np.log(P[1:] + 1e-16))) / np.mean(P[1:])
    a_tau = acf(s, 12 * tau)
    acf_tau = a_tau[np.clip((np.arange(1, 13) * tau / 2).astype(int), 1, None)]
    acf_abs = acf(s, 60)[2::2]
    d1 = np.diff(s); d2 = np.diff(s, 2)
    glob = np.array([tau, np.log(tau), f0, np.log(f0), np.log(len(s)), sent, np.log(hf + 1e-12), flat,
                     np.std(d1), np.std(d2) / (np.std(d1) + 1e-9), np.mean(s ** 3), np.mean(s ** 4),
                     np.mean(np.diff(np.sign(s)) != 0)])
    feat = np.concatenate([logC[:, R_IDX].ravel(), slope[:, R_IDX].ravel(), np.nan_to_num(tk, nan=0.0).ravel(),
                           np.isnan(tk).ravel().astype(float), glt.ravel(), gsl.ravel(), dv.ravel(), dv_fit.ravel(),
                           np.array(pe), np.log(bands + 1e-12), acf_tau, acf_abs, glob])
    aux = dict(tau=tau, slope=slope, logC=logC, takens=tk, gk_logT=glt, gk_slope=gsl, div=dv, npairs=np.array([npairs[m] for m in M_LIST]),
               hist=np.array([hist[m] for m in M_LIST]))
    return feat.astype(np.float32), aux


FEATURE_GROUPS = None


def feature_groups():
    """Index ranges of each evidence group inside the feature vector (for ablations)."""
    nm, nr = len(M_LIST), len(R_IDX)
    sizes = [('corr_logC', nm * nr), ('corr_slope', nm * nr), ('takens', nm * len(TK_R0)), ('takens_nan', nm * len(TK_R0)),
             ('gk_logT', nm * len(GK_H)), ('gk_slope', nm * len(GK_H)), ('div', len(DIV_M) * (K_DIV + 1)), ('div_fit', len(DIV_M) * 5),
             ('ordinal', 16), ('spectral', 8), ('acf_tau', 12), ('acf_abs', 30), ('global', 13)]
    out, i = {}, 0
    for k, n in sizes:
        out[k] = (i, i + n); i += n
    return out


def compact_columns():
    """Every second radius / bandwidth / cut-off / divergence step: halves the evidence vector
    (cheaper trees, little redundancy lost). Returns column indices and the remapped groups."""
    G = feature_groups()
    nm, nr = len(M_LIST), len(R_IDX)
    keep = []
    for g, (a, b) in G.items():
        idx = np.arange(a, b)
        if g in ('corr_logC', 'corr_slope'):
            idx = idx.reshape(nm, nr)[:, ::2].ravel()
        elif g in ('takens', 'takens_nan'):
            idx = idx.reshape(nm, len(TK_R0))[:, ::2].ravel()
        elif g in ('gk_logT', 'gk_slope'):
            idx = idx.reshape(nm, len(GK_H))[:, ::2].ravel()
        elif g == 'div':
            idx = idx.reshape(len(DIV_M), K_DIV + 1)[:, ::2].ravel()
        keep.append((g, idx))
    cols = np.concatenate([i for _, i in keep])
    groups, s = {}, 0
    for g, i in keep:
        groups[g] = (s, s + len(i)); s += len(i)
    return cols, groups
