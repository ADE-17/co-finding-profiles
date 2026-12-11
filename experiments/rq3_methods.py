"""RQ3: mitigation methods split into the prior-driven and remaining parts of the CM effect on edema FPR (Table 4).

expected(L_m)   = ARW curve of the same run at the method's effective association L_m (linear interpolation)
prior-driven    = binary effect - expected(L_m)
remaining       = expected(L_m) - method's own effect
"""
import json
import numpy as np
import pandas as pd
from cofind.data import RESULTS, SEEDS, label_group, load_chexpert, load_logits, run_dir, split
from cofind.metrics import auc, cofinding_effect, summarise, youden
from cofind.posthoc import dfr, leace_refit, standardised_features, val_halves
from cofind.weights import association, effective_association, jtt_weights, prw_weights

T, C = 'Edema', 'Cardiomegaly'
ARW = [0, .25, .5, 1, 2.5]
JTT_LAMBDA, MMD_ALPHA = [6, 20], [1, 10]


def worst_group_acc(sv, va):
    y, g = va[T].to_numpy(), label_group(va, T, C)
    pred = sv >= youden(sv, y)
    return min(np.mean(pred[g == k] == (k >= 2)) for k in range(4))


def one(df, seed):
    p = split(df, seed)
    tr, va, te = p['train'], p['val'], p['test']
    y, yv = te[T].to_numpy(), va[T].to_numpy()
    a = val_halves(va, seed)
    full = np.ones(len(va), bool)
    L0 = association(tr, T, C)

    def evaluate(sv, s, thr_rows=full):
        pred = (s >= youden(sv[thr_rows], yv[thr_rows])).astype(float)
        e = cofinding_effect(pred, y, te, T, C)
        return dict(auc=auc(y, s), dtpr=e['tpr'], dfpr=e['fpr'])

    curve = sorted([(L, evaluate(*load_logits(f'arw_{T}_CM_{L:g}', seed, T))['dfpr']) for L in ARW] +
                   [(L0, evaluate(*load_logits(f'binary_{T}', seed, T))['dfpr'])])
    expected = lambda L: float(np.interp(L, *zip(*curve)))

    rows = {'Binary': (evaluate(*load_logits(f'binary_{T}', seed, T)), L0),
            'ARW (L=1)': (evaluate(*load_logits(f'arw_{T}_CM_1', seed, T)), 1.)}

    q = np.array(json.loads((run_dir(f'groupdro_{T}_CM', seed)/'train_log.json').read_text())['q_mean_to_best'])
    p_tr = np.bincount(label_group(tr, T, C), minlength=4)/len(tr)
    rows['GroupDRO'] = (evaluate(*load_logits(f'groupdro_{T}_CM', seed, T)), effective_association(q/p_tr, tr, T, C))

    lam = max(JTT_LAMBDA, key=lambda v: worst_group_acc(load_logits(f'jtt_{T}_{v}', seed, T)[0], va))
    w = jtt_weights(np.load(run_dir(f'binary_{T}', seed)/'train_logits.npy'), tr[T].to_numpy(), lam)
    rows['JTT'] = (evaluate(*load_logits(f'jtt_{T}_{lam}', seed, T)), association(tr, T, C, w))

    alpha = max(MMD_ALPHA, key=lambda v: worst_group_acc(load_logits(f'cmmd_{T}_CM_{v}', seed, T)[0], va))
    rows['Cond. MMD'] = (evaluate(*load_logits(f'cmmd_{T}_CM_{alpha}', seed, T)), L0)

    with np.load(run_dir(f'binary_{T}', seed)/'features.npz') as z:
        fv, ft = standardised_features(z['val_features'].astype(np.float32), z['test_features'].astype(np.float32), a)
    rows['DFR'] = (evaluate(*dfr(fv, ft, va, T, C, a, seed), ~a), 1.)
    rows['LEACE'] = (evaluate(*leace_refit(fv, ft, va, T, C, a), ~a), association(va[a], T, C))

    rows['PRW'] = (evaluate(*load_logits(f'prw_{T}', seed, T)), association(tr, T, C, prw_weights(tr, tr, T)))

    b = rows['Binary'][0]['dfpr']
    return [dict(seed=seed, model=m, L=L, **r, expected=expected(L), prior_driven=b - expected(L),
                 remaining=expected(L) - r['dfpr'], choice={'JTT': lam, 'Cond. MMD': alpha}.get(m))
            for m, (r, L) in rows.items()]


def main():
    df = load_chexpert()
    per = pd.DataFrame([r for s in SEEDS for r in one(df, s)])
    RESULTS.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS/'rq3_methods_per_seed.csv', index=False)
    out = summarise(per.drop(columns='choice'), ['model'])
    out.to_csv(RESULTS/'rq3_methods.csv', index=False)
    pd.set_option('display.width', 250)
    show = out.copy()
    for c in ('auc', 'dtpr', 'dfpr', 'expected', 'prior_driven', 'remaining'):
        show[[c + '_mean', c + '_sd']] *= 100
    print(show.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
