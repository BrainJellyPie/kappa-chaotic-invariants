"""KAPPA - Kaplan-Yorke- and Pesin-consistent amortized estimation from physics evidence.

  theta = (D2, D_KY, log lambda1, log h)   [lambda1, h per sample]
  step 1: amortized regressors g_k(E(x)) on the physics evidence E(x) (ensembles of three gradient-boosted
           tree models with random feature subsampling, absolute-error loss),
  step 2: weighted projection onto the admissible set C = C_low U C_high (see project()),
           with weights = inverse squared out-of-fold residual scale of each head (estimated on
           training systems only, per noise level).
For theta* in the selected convex piece K,
  ||P(theta_hat) - theta*||_W^2 <= ||theta_hat - theta*||_W^2 - ||theta_hat - P(theta_hat)||_W^2.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

TARGETS = ('d2', 'dky', 'loglam', 'logh')


def gbm(seed=0, loss='absolute_error', max_features=0.35, max_iter=200, lr=0.1, leaves=31, min_leaf=30):
    return HistGradientBoostingRegressor(loss=loss, max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves,
                                         min_samples_leaf=min_leaf, l2_regularization=1e-2, max_features=max_features,
                                         random_state=seed)


def _proj_dims(a, b, wa, wb, lo, hi):
    """Weighted projection of (D2, D_KY) = (a, b) onto {lo <= D_KY <= hi, D2 <= D_KY} (faces enumerated)."""
    c = (wa * a + wb * b) / (wa + wb)
    cands = [np.stack([a, b], 1), np.stack([c, c], 1),
             np.stack([a, np.full_like(b, lo)], 1), np.stack([a, np.full_like(b, hi)], 1),
             np.stack([np.minimum(a, lo), np.full_like(b, lo)], 1), np.stack([np.minimum(a, hi), np.full_like(b, hi)], 1)]
    best = np.full(len(a), np.inf); sol = np.zeros((len(a), 2))
    for cd in cands:
        feas = (cd[:, 1] >= lo - 1e-12) & (cd[:, 1] <= hi + 1e-12) & (cd[:, 0] <= cd[:, 1] + 1e-12)
        obj = wa * (cd[:, 0] - a) ** 2 + wb * (cd[:, 1] - b) ** 2
        take = feas & (obj < best)
        best[take] = obj[take]; sol[take] = cd[take]
    return sol, best


def project(P, W, union=True, return_piece=False):
    """Weighted projection of raw predictions P = (D2, D_KY, log lam1, log h) onto the admissible set.

    convex part   C0 = {D_KY >= 2, D2 <= D_KY, log h >= log lam1}
    Kaplan-Yorke-Pesin refinement (flows): a second positive exponent forces D_KY >= 3, hence
        C = C_low U C_high,  C_low = {2 <= D_KY <= 3, D2 <= D_KY, log h = log lam1},
                             C_high = {D_KY >= 3, D2 <= D_KY, log h >= log lam1}.
    The projection onto the union is the nearer of the two convex projections."""
    a, b, l, h = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    wa, wb, wl, wh = W[:, 0], W[:, 1], W[:, 2], W[:, 3]
    m = (wl * l + wh * h) / (wl + wh)
    if not union:
        dims, _ = _proj_dims(a, b, wa, wb, 2.0, np.inf)
        v = h < l
        Q = P.copy(); Q[:, :2] = dims; Q[v, 2] = m[v]; Q[v, 3] = m[v]
        return Q
    # C_low: D_KY in [2, 3], log h = log lam1
    dl, ol = _proj_dims(a, b, wa, wb, 2.0, 3.0)
    ol = ol + wl * (m - l) ** 2 + wh * (m - h) ** 2
    # C_high: D_KY >= 3, log h >= log lam1
    dh, oh = _proj_dims(a, b, wa, wb, 3.0, np.inf)
    v = h < l
    lh = np.where(v, m, l); hh = np.where(v, m, h)
    oh = oh + wl * (lh - l) ** 2 + wh * (hh - h) ** 2
    low = ol <= oh
    Q = np.empty_like(P)
    Q[:, :2] = np.where(low[:, None], dl, dh)
    Q[:, 2] = np.where(low, m, lh); Q[:, 3] = np.where(low, m, hh)
    return (Q, low) if return_piece else Q


def violations(P, tol=1e-9):
    dky_lt2 = P[:, 1] < 2.0 - tol
    d2_gt = P[:, 0] > P[:, 1] + tol
    h_lt = P[:, 3] < P[:, 2] - tol
    pesin_ky = (P[:, 3] > P[:, 2] + tol) & (P[:, 1] < 3.0 - tol)     # two positive exponents but D_KY < 3
    return dict(dky_lt2=float(np.mean(dky_lt2)), d2_gt_dky=float(np.mean(d2_gt)), h_lt_lam=float(np.mean(h_lt)),
                pesin_ky=float(np.mean(pesin_ky)), any=float(np.mean(dky_lt2 | d2_gt | h_lt | pesin_ky)))


class SeedEnsemble:
    """Average of gradient-boosted trees that differ only in their random feature subsampling."""
    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], 0)


def fit_predict(Ftr, Ytr, Fte, seed=0, n_seeds=3, **kw):
    out = np.zeros((len(Fte), Ytr.shape[1]))
    models = []
    for k in range(Ytr.shape[1]):
        ok = np.isfinite(Ytr[:, k])                       # D2 labels can be missing for some systems
        ens = SeedEnsemble([gbm(seed=100 * seed + 10 * k + j, **kw).fit(Ftr[ok], Ytr[ok, k]) for j in range(n_seeds)])
        out[:, k] = ens.predict(Fte); models.append(ens)
    return out, models


def oof_scales(Ftr, Ytr, groups, noise, n_inner=3, seed=0, **kw):
    """Out-of-fold residual scale (mean absolute residual) of each head, per noise level,
    using an inner GroupKFold over the training systems only."""
    oof = np.zeros_like(Ytr)
    for itr, ite in GroupKFold(n_splits=n_inner).split(Ftr, groups=groups):
        oof[ite], _ = fit_predict(Ftr[itr], Ytr[itr], Ftr[ite], seed=seed, n_seeds=1, **kw)
    sc = {}
    for nz in np.unique(noise):
        r = np.nanmean(np.abs(oof[noise == nz] - Ytr[noise == nz]), 0)
        sc[float(nz)] = np.maximum(r, 1e-3)
    return sc, oof


def weights_for(noise, scales):
    keys = np.array(sorted(scales))
    W = np.zeros((len(noise), 4))
    for i, nz in enumerate(noise):
        k = keys[np.argmin(np.abs(keys - nz))]
        W[i] = 1.0 / scales[float(k)] ** 2
    return W
