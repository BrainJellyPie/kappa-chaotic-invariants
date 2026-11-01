"""Check the reference invariants and curate the library.

Inclusion criteria (all on references recomputed here, never on catalogue labels):
  (a) chaotic: lambda1 * period >= 0.02, positive in both halves of the run, half-to-half difference <= 0.45 lambda1
  (b) dissipative: sum of exponents < -0.1 lambda1 (excludes volume-preserving flows); a flow-direction
      exponent is resolved (min |lambda_i| <= 0.12 lambda1);  (c) D_KY stable: |D_KY(half1) - D_KY(half2)| < 0.15, 2 <= D_KY <= 8
  A D2 label is attached only if the long-record GP has a resolved scaling region: spread over the three
  trajectories < 0.15, local-slope s.d. inside the scaling window <= 0.10, and D2 <= D_KY + 0.10
  (D2 <= D1 <= D_KY); otherwise the system stays in the library for D_KY, lambda1 and h only.
Writes results/library.json and results/reference_check.json.
"""
import numpy as np, json, os, zlib
import dysts

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'results')
META = json.load(open(os.path.join(os.path.dirname(dysts.__file__), 'data', 'chaotic_attractors.json')))


def pesin_h(lam):
    """Pesin entropy sum of positive exponents, with the flow-direction exponent (smallest |lambda|) set to zero."""
    lam = np.asarray(lam, float)
    return float(np.clip(np.delete(lam, np.argmin(np.abs(lam))), 0, None).sum())


def small_scale_gap(R, floor_pairs=2000, width=0.4):
    """Mean local slope over the smallest resolved 0.4 decade (>= 2000 pairs) minus the plateau value.
    A large positive gap means the dimension keeps growing towards small scales (no single plateau)."""
    lrg = np.arange(-4.0, 1.6, 0.02)
    lc = np.array(R['logC']); sl = np.array(R['slope'])
    total = R.get('total', 4000 * 45000.0)
    ok = np.where(lc >= np.log10(floor_pairs / total))[0]
    if len(ok) == 0:
        return np.inf
    a0 = ok[0]; b0 = a0 + int(round(width / 0.02))
    return float(np.mean(sl[a0:b0]) - R['d2'])


def main():
    lyap = json.load(open(os.path.join(RES, 'ref_lyap.json')))
    lyap.update(json.load(open(os.path.join(RES, 'ref_lyap_extra.json'))))
    d2 = json.load(open(os.path.join(RES, 'ref_d2.json')))
    systems, check = {}, {}
    for name in sorted(d2):
        L = lyap.get(name)
        R = d2[name]
        a = dict(name=name, reasons=[])
        if L is None or 'lam' not in L:
            a['reasons'].append('no spectrum'); check[name] = a; continue
        lam = np.array(L['lam']); l1, l2 = L['lam_half1'][0], L['lam_half2'][0]
        per = L['period']
        a.update(lam=lam.tolist(), dky=L['dky'], d2=R['d2'], d2_traj_sd=R['d2_traj_sd'], d2_win_sd=R['d2_win_sd'], period=per,
                 lam1_per_period=float(lam[0] * per), catalogue_d2=META.get(name, {}).get('correlation_dimension'),
                 catalogue_dky=META.get(name, {}).get('kaplan_yorke_dimension'), family=L.get('family', 'dysts'),
                 nonautonomous=bool(META.get(name, {}).get('nonautonomous', False)), dim=R['dim'])
        if lam[0] * per < 0.02: a['reasons'].append('not chaotic')
        if min(l1, l2) <= 0 or abs(l1 - l2) / max(abs(lam[0]), 1e-12) > 0.45: a['reasons'].append('lambda1 unstable')
        if lam.sum() >= -0.1 * lam[0]: a['reasons'].append('not dissipative')
        if np.min(np.abs(lam)) > 0.12 * abs(lam[0]): a['reasons'].append('no flow exponent')
        if abs(L['dky_h1'] - L['dky_h2']) >= 0.15: a['reasons'].append('D_KY unstable')
        if not (2.0 <= L['dky'] <= 8.0): a['reasons'].append('D_KY out of range')
        # D2 label: kept only where the long-record GP has a resolved, stable scaling region
        d2_ok, d2_note = True, ''
        if not np.isfinite(R['d2']) or not np.isfinite(R['d2_traj_sd']) or R['d2_traj_sd'] >= 0.15:
            d2_ok, d2_note = False, 'D2 unresolved'
        else:
            lrg = np.arange(-4.0, 1.6, 0.02)
            sl = np.array(R['slope']); w = (lrg >= R['win'][0] - 1e-9) & (lrg <= R['win'][1] + 1e-9)
            a['plateau_sd'] = float(np.std(sl[w]))
            a['small_scale_gap'] = small_scale_gap(R)
            if a['plateau_sd'] > 0.10:
                d2_ok, d2_note = False, 'D2 no plateau'
            elif a['small_scale_gap'] > 0.25:
                d2_ok, d2_note = False, 'D2 scale-dependent'
            elif R['d2'] > L['dky'] + 0.10:
                d2_ok, d2_note = False, 'D2 > D_KY'
        a['d2_ok'] = d2_ok; a['d2_note'] = d2_note
        check[name] = a
        if a['reasons']:
            continue
        Z = np.load(os.path.join(ROOT, 'data', 'traj60', name + '.npz'))
        X = Z['X']
        sd = X.reshape(-1, X.shape[-1]).std(0)
        good = [int(i) for i in np.where(sd > 1e-6 * sd.max())[0]]
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        obs = good if len(good) <= 3 else sorted(int(i) for i in rng.choice(good, 3, replace=False))
        h = pesin_h(lam)
        systems[name] = dict(file=os.path.join(ROOT, 'data', 'traj60', name + '.npz'), observables=obs, period=per,
                             d2=float(R['d2']) if d2_ok else float('nan'), d2_ok=d2_ok, dky=float(L['dky']), lam1=float(lam[0]), h=h, lam=lam.tolist(),
                             family=a['family'], cluster=None, d2_sd=float(max(R['d2_traj_sd'], R['d2_win_sd'])) if d2_ok else float('nan'),
                             dky_sd=float(abs(L['dky_h1'] - L['dky_h2']) / 2), dim=R['dim'])
    lib = dict(systems=systems, external={})
    mgf = os.path.join(RES, 'ref_lyap_mg.json')
    if os.path.exists(mgf):
        mg = json.load(open(mgf)); mgd2 = json.load(open(os.path.join(RES, 'ref_d2_mg.json')))
        for n, L in mg.items():
            lam = np.array(L['lam'])
            gap = small_scale_gap(mgd2[n])
            ok_d2 = gap <= 0.25 and mgd2[n]['d2'] <= L['dky'] + 0.10
            check[n] = dict(name=n, reasons=[], d2=mgd2[n]['d2'], dky=L['dky'], small_scale_gap=gap, d2_ok=bool(ok_d2), family='MackeyGlass',
                            catalogue_d2=None, catalogue_dky=None, lam=lam.tolist(), external=True)
            print('external', n, 'D2', round(mgd2[n]['d2'], 3), 'gap', round(gap, 3), 'D_KY', round(L['dky'], 3), 'D2 label' if ok_d2 else 'no D2 label')
            lib['external'][n] = dict(file=os.path.join(ROOT, 'data', 'traj60_mg', n + '.npz'), observables=[0], period=L['period'],
                                      d2=float(mgd2[n]['d2']) if ok_d2 else float('nan'), d2_raw=float(mgd2[n]['d2']), dky=float(L['dky']), lam1=float(lam[0]), h=pesin_h(lam),
                                      lam=lam.tolist(), tau=L['tau'], family='MackeyGlass', d2_sd=float(mgd2[n]['d2_sd']))
    json.dump(lib, open(os.path.join(RES, 'library.json'), 'w'), indent=1)
    json.dump(check, open(os.path.join(RES, 'reference_check.json'), 'w'), indent=1)
    rej = {n: a['reasons'] for n, a in check.items() if a['reasons']}
    print('included', len(systems), 'rejected', len(rej), 'with D2 label', sum(1 for v in systems.values() if v['d2_ok']))
    for n, a in check.items():
        if not a['reasons'] and not a.get('d2_ok', True):
            print('   no D2 label:', n, a.get('d2_note'), round(a['d2'], 3) if a['d2'] == a['d2'] else a['d2'], 'D_KY', round(a['dky'], 3))
    for n, r in rej.items():
        print('  ', n, r)


if __name__ == '__main__':
    main()
