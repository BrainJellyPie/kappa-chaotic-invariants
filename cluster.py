"""Assign every library system to a cluster of dynamically similar systems (for leave-cluster-out).

Per system: median physics-evidence vector of its clean main-set windows; features rank-normalised;
Ward hierarchical clustering into at most 24 clusters. Members of each parametric family (Lorenz-96 rings,
Rossler rings, Lorenz chains) are forced into one cluster, so a family is never split across folds.
"""
import numpy as np, json, os
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'results')
lib = json.load(open(os.path.join(RES, 'library.json')))
Z = np.load(os.path.join(ROOT, 'data', 'windows_main.npz'), allow_pickle=True)
F, names, noise = Z['F'], Z['name'], Z['noise']
F = np.nan_to_num(F)
sysn = sorted(lib['systems'])
M = np.array([np.median(F[(names == n) & (noise == 0)], 0) for n in sysn])
R = np.apply_along_axis(lambda c: rankdata(c) / len(c), 0, M)
R = R[:, R.std(0) > 1e-6]
lab = fcluster(linkage(R, 'ward'), 24, 'maxclust')
cl = {n: int(l) for n, l in zip(sysn, lab)}
for fam in ('Lorenz96Ring', 'RosslerRing', 'LorenzChain'):
    mem = [n for n in sysn if lib['systems'][n]['family'] == fam]
    if not mem:
        continue
    vals, cnt = np.unique([cl[n] for n in mem], return_counts=True)
    keep = int(vals[np.argmax(cnt)])
    merged = set(cl[n] for n in mem)
    for n in sysn:
        if cl[n] in merged:
            cl[n] = keep
for n in sysn:
    lib['systems'][n]['cluster'] = cl[n]
json.dump(lib, open(os.path.join(RES, 'library.json'), 'w'), indent=1)
ids = sorted(set(cl.values()))
print(len(ids), 'clusters; sizes', sorted([sum(1 for v in cl.values() if v == c) for c in ids], reverse=True))
for c in ids:
    print(c, [n for n in sysn if cl[n] == c])
