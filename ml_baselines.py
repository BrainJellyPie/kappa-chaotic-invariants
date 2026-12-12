"""Learned raw-series baselines on the same system-held-out folds as KAPPA.

  * MiniRocket (10k features) + RidgeCV, one model per training length
  * catch22 + gradient-boosted trees
  * InceptionTime-style 1-D CNN (JAX; 3 inception blocks, kernels 5/11/23, 48 channels), trained on random
    1000-sample crops (2x average-pooled), global average pooling, 1500 AdamW steps
Usage: python ml_baselines.py <method> [repeat]   -> results/pred_<method>_r<repeat>.npz
Predictions cover the OOF main set and every stress set (via the fold holding the system out) and the
Mackey-Glass set (model trained on the whole library).
"""
import numpy as np, os, sys, time, warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV
from protocol import load_library, targets, stratified_system_folds, ROOT

LIB = load_library()
SETS = ['main', 'length', 'noise30', 'rate', 'mg', 'color']


def load(setname):
    Z = np.load(os.path.join(ROOT, 'data', f'windows_{setname}.npz'), allow_pickle=True)
    return {k: Z[k] for k in ('raw', 'name', 'N', 'noise', 'ppp')}


def zs(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)


# ----------------------------------------------------------------------------------- MiniRocket
def minirocket_fit_predict(Xtr_by_len, Ytr_by_len, X_eval):
    from aeon.transformations.collection.convolution_based import MiniRocket
    def fit_one(Xtr, Y):
        mr = MiniRocket(n_kernels=10000, random_state=0)
        Ftr = mr.fit_transform(Xtr[:, None, :].astype(np.float32))
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
        ym, ys = np.nanmean(Y, 0), np.nanstd(Y, 0)
        rs = []
        for k in range(Y.shape[1]):
            ok = np.isfinite(Y[:, k])
            rs.append(RidgeCV(alphas=np.logspace(-1, 5, 14)).fit(((Ftr - mu) / sd)[ok], (Y[ok, k] - ym[k]) / ys[k]))
        return (mr, mu, sd, rs, ym, ys)

    models = {}
    for L, Xtr in Xtr_by_len.items():
        models[L] = fit_one(Xtr, Ytr_by_len[L])
    out = np.zeros((len(X_eval), 4))
    lens = np.array([len(x) for x in X_eval])
    for Le in np.unique(lens):
        ii = np.where(lens == Le)[0]
        L = max([l for l in models if l <= Le], default=None)
        if L is None:                                   # shorter than every training length: model on cropped windows
            L = Le
            Xc = Xtr_by_len[min(Xtr_by_len)][:, :Le]
            models[L] = fit_one(Xc, Ytr_by_len[min(Xtr_by_len)])
        mr, mu, sd, rs, ym, ys = models[L]
        n_chunk = Le // L                               # longer windows: average over non-overlapping chunks
        acc = 0
        for c in range(n_chunk):
            f = mr.transform(np.stack([X_eval[i][c * L:(c + 1) * L] for i in ii])[:, None, :].astype(np.float32))
            acc = acc + np.stack([r.predict((f - mu) / sd) for r in rs], 1) * ys + ym
        out[ii] = acc / n_chunk
    return out


# ----------------------------------------------------------------------------------- catch22
def catch22_features(X_list):
    from aeon.transformations.collection.feature_based import Catch22
    c = Catch22(catch24=True, replace_nans=True, n_jobs=-1)
    lens = np.array([len(x) for x in X_list]); out = np.zeros((len(X_list), 24))
    for L in np.unique(lens):
        ii = np.where(lens == L)[0]
        out[ii] = c.fit_transform(np.stack([X_list[i] for i in ii])[:, None, :])
    return out


# ----------------------------------------------------------------------------------- CNN (JAX)
def cnn_train_predict(Xtr_list, Ytr, X_eval_list, steps=1500, seed=0, B=32):
    import jax, jax.numpy as jnp, optax
    key = jax.random.PRNGKey(seed)
    ym, ys = np.nanmean(Ytr, 0), np.nanstd(Ytr, 0)
    Yn = (Ytr - ym) / ys
    Mk = np.isfinite(Yn).astype(np.float32); Yn = np.nan_to_num(Yn)
    CH = 16
    KS = (5, 11, 23)

    def conv_init(k, kw, cin, cout):
        return jax.random.normal(k, (kw, cin, cout)) * np.sqrt(2.0 / (kw * cin))

    def init(key):
        p = {}; cin = 1
        for b in range(3):
            for j, kw in enumerate(KS):
                key, k = jax.random.split(key)
                p[f'b{b}k{j}'] = conv_init(k, kw, cin, CH)
            key, k = jax.random.split(key)
            p[f'b{b}res'] = conv_init(k, 1, cin, 3 * CH)
            cin = 3 * CH
        key, k1, k2 = jax.random.split(key, 3)
        p['d1'] = jax.random.normal(k1, (cin, 64)) * np.sqrt(2.0 / cin); p['d1b'] = jnp.zeros(64)
        p['d2'] = jax.random.normal(k2, (64, 4)) * np.sqrt(1.0 / 64); p['d2b'] = jnp.zeros(4)
        return p

    def conv(x, w):
        return jax.lax.conv_general_dilated(x, w, (1,), 'SAME', dimension_numbers=('NWC', 'WIO', 'NWC'))

    def forward(p, x):
        h = 0.5 * (x[:, 0::2] + x[:, 1::2])[..., None]          # 2x average pooling of the input
        for b in range(3):
            y = jnp.concatenate([conv(h, p[f'b{b}k{j}']) for j in range(3)], -1)
            y = (y - y.mean(-1, keepdims=True)) / (y.std(-1, keepdims=True) + 1e-5)
            h = jax.nn.relu(y + conv(h, p[f'b{b}res']))
            h = jax.lax.reduce_window(h, -jnp.inf, jax.lax.max, (1, 2, 1), (1, 2, 1), 'VALID')
        g = h.mean(1)
        g = jax.nn.relu(g @ p['d1'] + p['d1b'])
        return g @ p['d2'] + p['d2b']

    def loss(p, x, y, mk):
        return (optax.huber_loss(forward(p, x), y, delta=1.0) * mk).sum() / mk.sum()

    params = init(key)
    sched = optax.cosine_decay_schedule(2e-3, steps)
    opt = optax.adamw(sched, weight_decay=1e-4); st = opt.init(params)

    @jax.jit
    def step(p, s, x, y, mk):
        l, g = jax.value_and_grad(loss)(p, x, y, mk)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    fwd = jax.jit(forward)
    rng = np.random.default_rng(seed)
    n = len(Xtr_list)
    for it in range(steps):
        idx = rng.integers(0, n, B)
        xb = np.empty((B, 1000), np.float32)
        for j, i in enumerate(idx):
            x = Xtr_list[i]; o = rng.integers(0, len(x) - 1000 + 1)
            xb[j] = zs(x[o:o + 1000])
        params, st, l = step(params, st, xb, Yn[idx].astype(np.float32), Mk[idx])
    out = np.zeros((len(X_eval_list), 4))
    lens = np.array([len(x) for x in X_eval_list])
    for L in np.unique(lens):
        ii = np.where(lens == L)[0]
        for c in range(0, len(ii), 256):
            jj = ii[c:c + 256]
            xb = np.stack([zs(X_eval_list[j]) for j in jj]).astype(np.float32)
            out[jj] = np.asarray(fwd(params, xb))
    return out * ys + ym


def window_list(D):
    return [D['raw'][i, :D['N'][i]].astype(np.float64) for i in range(len(D['N']))]


if __name__ == '__main__':
    method = sys.argv[1]; rep = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    fold = stratified_system_folds(LIB, seed=rep)
    data = {s: load(s) for s in SETS}
    lists = {s: window_list(data[s]) for s in SETS}
    Ymain = targets(data['main']['name'], data['main']['ppp'], LIB)
    fmain = np.array([fold[n] for n in data['main']['name']])
    preds = {s: np.full((len(lists[s]), 4), np.nan) for s in SETS}
    t0 = time.time()
    feats = None
    if method == 'catch22':
        feats = {s: catch22_features(lists[s]) for s in SETS}
        print('catch22 features', round(time.time() - t0), flush=True)
    for f in list(range(5)) + ['all']:
        tr = (fmain != f) if f != 'all' else np.ones(len(fmain), bool)
        evals = {}
        for s in SETS:
            if s == 'mg':
                if f == 'all':
                    evals[s] = np.arange(len(lists[s]))
            elif f != 'all':
                fs = np.array([fold[n] for n in data[s]['name']])
                evals[s] = np.where(fs == f)[0]
        Xev = [lists[s][i] for s in evals for i in evals[s]]
        if method == 'minirocket':
            Ns = data['main']['N']
            Xtr_by = {L: np.stack([lists['main'][i] for i in np.where(tr & (Ns == L))[0]]) for L in (1000, 2000)}
            Ytr_by = {L: Ymain[tr & (Ns == L)] for L in (1000, 2000)}
            P = minirocket_fit_predict(Xtr_by, Ytr_by, Xev)
        elif method == 'catch22':
            from kappa_model import gbm
            Fev = np.vstack([feats[s][evals[s]] for s in evals])
            P = np.zeros((len(Fev), 4))
            for k in range(4):
                ok = tr & np.isfinite(Ymain[:, k])
                P[:, k] = gbm(seed=k, loss='absolute_error', max_features=1.0).fit(feats['main'][ok], Ymain[ok, k]).predict(Fev)
        elif method == 'cnn':
            Xtr = [lists['main'][i] for i in np.where(tr)[0]]
            P = cnn_train_predict(Xtr, Ymain[tr], Xev, seed=rep)
        c = 0
        for s in evals:
            preds[s][evals[s]] = P[c:c + len(evals[s])]; c += len(evals[s])
        print(method, 'fold', f, round(time.time() - t0), flush=True)
    np.savez(os.path.join(ROOT, 'results', f'pred_{method}_r{rep}.npz'), **{s: preds[s] for s in SETS})
    print('done', method, round(time.time() - t0))
