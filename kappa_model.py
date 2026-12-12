"""KAPPA - Kaplan-Yorke and Pesin projected amortized estimation from dynamical indicators.

  theta = (D2, D_KY, log lambda1, log h)   [lambda1, h per sample]
  step 1: amortized regressors g_k(E(x)) on the dynamical indicators E(x) (ensembles of three gradient-boosted
           tree models with random feature subsampling, absolute-error loss),
  step 2: weighted projection onto the admissible set C = union of the pieces C_p (see project()),
           with weights = inverse squared out-of-fold residual scale of each head (estimated on
           training systems only, per noise level).
For theta* in the selected convex piece K,
  ||P(theta_hat) - theta*||_W^2 <= ||theta_hat - theta*||_W^2 - ||theta_hat - P(theta_hat)||_W^2.
"""
import os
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


P_MAX = 7                                     # pieces p = 1..P_MAX cover D_KY up to the library bound of 8


def _proj_strip(l, h, wl, wh, width):
    """Weighted projection of (log lam1, log h) = (l, h) onto {0 <= h - l <= width}; returns (l', h', cost)."""
    d = h - l
    c = np.clip(d, 0.0, width)                 # target value of h - l
    s = (d - c) / (wl + wh)
    lp = l + s * wh; hp = h - s * wl
    return lp, hp, (d - c) ** 2 * wl * wh / (wl + wh)


def project(P, W, mode='full', return_piece=False):
    """Weighted projection of raw predictions P = (D2, D_KY, log lam1, log h) onto the admissible set.

    For a flow with p positive exponents, Pesin's identity gives lambda1 <= h <= p lambda1 and the flow
    exponent gives D_KY >= p + 1 (Proposition 1). With p as the piece index,
        C = U_{p=1..P_MAX} C_p,   C_p = {D_KY >= p + 1, D2 <= D_KY, 0 <= log h - log lam1 <= log p},
    each piece a closed convex polyhedron and a product of a planar region in (D2, D_KY) and a strip in
    (log lam1, log h). The projection onto C is the nearest of the piecewise projections.
    mode = 'full'   : generalized set above (default)
           'two'    : two pieces of the first submission, {2 <= D_KY <= 3, h = lam1} U {D_KY >= 3, h >= lam1}
           'convex' : convex relations only, {D_KY >= 2, D2 <= D_KY, h >= lam1}"""
    a, b, l, h = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    wa, wb, wl, wh = W[:, 0], W[:, 1], W[:, 2], W[:, 3]
    if mode == 'convex':
        dims, _ = _proj_dims(a, b, wa, wb, 2.0, np.inf)
        lp, hp, _ = _proj_strip(l, h, wl, wh, np.inf)
        Q = P.copy(); Q[:, :2] = dims; Q[:, 2] = lp; Q[:, 3] = hp
        return (Q, np.ones(len(P), int)) if return_piece else Q
    if mode == 'two':
        pieces = [(2.0, 3.0, 0.0), (3.0, np.inf, np.inf)]
    else:
        pieces = [(p + 1.0, np.inf, np.log(p)) for p in range(1, P_MAX + 1)]
    best = np.full(len(P), np.inf); Q = np.empty_like(P); piece = np.zeros(len(P), int)
    for k, (lo, hi, width) in enumerate(pieces, start=1):
        dims, od = _proj_dims(a, b, wa, wb, lo, hi)
        lp, hp, os_ = _proj_strip(l, h, wl, wh, width)
        obj = od + os_
        take = obj < best - 1e-15
        best[take] = obj[take]; piece[take] = k
        Q[take, :2] = dims[take]; Q[take, 2] = lp[take]; Q[take, 3] = hp[take]
    return (Q, piece) if return_piece else Q


def in_piece(Y, p, tol=1e-9):
    """Membership of the rows of Y in the piece C_p of the generalized admissible set."""
    d = Y[:, 3] - Y[:, 2]
    return (Y[:, 1] >= p + 1 - tol) & (Y[:, 0] <= Y[:, 1] + tol) & (d >= -tol) & (d <= np.log(p) + tol)


def violations(P, tol=1e-9):
    """Share of rows violating each relation of Proposition 1, with tolerance tol on every inequality.
    ky_pesin: log h - log lam1 > log(p_max) where p_max = floor(D_KY) - 1 is the largest number of positive
    exponents compatible with D_KY (Proposition 1(iv)); for p_max = 1 this is h > lam1 with D_KY < 3."""
    dky_lt2 = P[:, 1] < 2.0 - tol
    d2_gt = P[:, 0] > P[:, 1] + tol
    h_lt = P[:, 3] < P[:, 2] - tol
    pmax = np.maximum(np.floor(P[:, 1] + tol) - 1, 1)
    ky_pesin = (~dky_lt2) & (P[:, 3] - P[:, 2] > np.log(pmax) + tol)
    return dict(dky_lt2=float(np.mean(dky_lt2)), d2_gt_dky=float(np.mean(d2_gt)), h_lt_lam=float(np.mean(h_lt)),
                ky_pesin=float(np.mean(ky_pesin)), any=float(np.mean(dky_lt2 | d2_gt | h_lt | ky_pesin)))


class SeedEnsemble:
    """Average of gradient-boosted trees that differ only in their random feature subsampling."""
    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], 0)


def fit_predict(Ftr, Ytr, Fte, seed=0, n_seeds=None, **kw):
    if n_seeds is None:                                   # number of tree models averaged by each regression model
        n_seeds = int(os.environ.get('KAPPA_SEEDS', 3))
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
