"""RQ3: split each mitigation method's CM effect on edema FPR into the prior-driven and remaining parts.

expected(L_m) = ARW curve of the same seed at the method's effective association L_m (linear interpolation)
prior-driven  = binary effect - expected(L_m)
remaining     = expected(L_m) - method's own effect
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from common import RUNS, SEEDS, association, auc, cofinding_effect, group, load_chexpert, logits, prw_weights, report, split, youden

T, C = 'Edema', 'Cardiomegaly'


def leace(x, z, eps=1e-6):
    """LEACE (Belrose et al. 2023): least-squares linear erasure of z from x."""
    mu = x.mean(0)
    xc, zc = x - mu, z - z.mean(0)
    sxx, sxz = xc.T @ xc/len(x), xc.T @ zc/len(x)
    val, vec = np.linalg.eigh(sxx)
    val = np.clip(val, eps*val.max(), None)
    w, w_inv = (vec/np.sqrt(val)) @ vec.T, (vec*np.sqrt(val)) @ vec.T
    q, r = np.linalg.qr(w @ sxz)
    q = q[:, np.abs(np.diag(r)) > 1e-8*np.abs(r).max()]
    proj = w_inv @ q @ q.T @ w
    return lambda f: f - (f - mu) @ proj.T


def head(x, y, rows):
    m = LogisticRegression(C=0.1, max_iter=2000).fit(x[rows], y[rows])
    return m.coef_[0], m.intercept_[0]


def one(df, seed):
    tr, va, te = split(df, seed).values()
    y, yv = te[T].to_numpy(), va[T].to_numpy()
    gv = group(va, T, C)
    pids = va.patient_id.unique()                       # patient-disjoint validation halves: A (fit), B (threshold)
    a = va.patient_id.isin(np.random.default_rng(seed).permutation(pids)[:len(pids)//2]).to_numpy()

    def evaluate(sv, s, thr=np.ones(len(va), bool)):
        pred = (s >= youden(sv[thr], yv[thr])).astype(float)
        e = cofinding_effect(pred, y, te, T, C)
        return dict(auc=auc(y, s), dtpr=e['tpr'], dfpr=e['fpr'])

    def worst_group(sv):
        pred = sv >= youden(sv, yv)
        return min(np.mean(pred[gv == k] == (k >= 2)) for k in range(4))

    L0 = association(tr, T, C)
    curve = sorted([(L, evaluate(*logits(f'arw_{T}_CM_{L:g}', seed, T))['dfpr']) for L in (0, .25, .5, 1, 2.5)]
                   + [(L0, evaluate(*logits(f'binary_{T}', seed, T))['dfpr'])])
    res = {'Binary': (evaluate(*logits(f'binary_{T}', seed, T)), L0),
           'ARW (L=1)': (evaluate(*logits(f'arw_{T}_CM_1', seed, T)), 1.)}

    # GroupDRO: L_m from the time-averaged group weights
    q = np.array(json.load(open(f'{RUNS}/groupdro_{T}_CM/seed_{seed}/train_log.json'))['q_mean_to_best'])
    p = np.bincount(group(tr, T, C), minlength=4)/len(tr)
    res['GroupDRO'] = (evaluate(*logits(f'groupdro_{T}_CM', seed, T)), association(tr, T, C, (q/p)[group(tr, T, C)]))

    # JTT and conditional MMD: hyperparameter with the best validation worst-group accuracy
    lam = max([6, 20], key=lambda v: worst_group(logits(f'jtt_{T}_{v}', seed, T)[0]))
    err = (np.load(f'{RUNS}/binary_{T}/seed_{seed}/train_logits.npy') >= 0) != (tr[T].to_numpy() == 1)
    res['JTT'] = (evaluate(*logits(f'jtt_{T}_{lam}', seed, T)), association(tr, T, C, np.where(err, lam, 1.)))
    alpha = max([1, 10], key=lambda v: worst_group(logits(f'cmmd_{T}_CM_{v}', seed, T)[0]))
    res['Cond. MMD'] = (evaluate(*logits(f'cmmd_{T}_CM_{alpha}', seed, T)), L0)

    # DFR and LEACE: new head on the frozen binary-model features (fit on half A, threshold on half B)
    with np.load(f'{RUNS}/binary_{T}/seed_{seed}/features.npz') as z:
        fv, ft = z['val_features'].astype(np.float64), z['test_features'].astype(np.float64)
    mu, sd = fv[a].mean(0), fv[a].std(0) + 1e-6
    fv, ft = (fv - mu)/sd, (ft - mu)/sd
    rng, idx, heads = np.random.default_rng(seed), np.where(a)[0], []
    for _ in range(10):                                 # group-balanced subsamples
        n = min(np.sum(gv[idx] == k) for k in range(4))
        heads.append(head(fv, yv, np.concatenate([rng.choice(idx[gv[idx] == k], n, replace=False) for k in range(4)])))
    w, b = np.mean([h[0] for h in heads], 0), np.mean([h[1] for h in heads])
    res['DFR'] = (evaluate(fv @ w + b, ft @ w + b, ~a), 1.)
    erase = leace(fv[a], va[C].to_numpy()[a, None].astype(float))
    ev, et = erase(fv), erase(ft)
    w, b = head(ev, yv, a)
    res['LEACE'] = (evaluate(ev @ w + b, et @ w + b, ~a), association(va[a], T, C))

    res['PRW'] = (evaluate(*logits(f'prw_{T}', seed, T)), association(tr, T, C, prw_weights(tr, tr, T)))

    xs, ys = zip(*curve)
    base = res['Binary'][0]['dfpr']
    return [dict(model=m, seed=seed, L=L, **r, expected=np.interp(L, xs, ys),
                 prior_driven=base - np.interp(L, xs, ys), remaining=np.interp(L, xs, ys) - r['dfpr'])
            for m, (r, L) in res.items()]


if __name__ == '__main__':
    df = load_chexpert()
    report([r for s in SEEDS for r in one(df, s)], ['model'])
