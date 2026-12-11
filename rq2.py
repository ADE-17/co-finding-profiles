"""RQ2: (a) edema models trained with ARW(L), evaluated on the unchanged test split; simulated shift.
(b) Bayes prediction (Eq. 7) of every ARW model from the binary model, compared with the retrained model."""
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from common import (HEART, RUNS, SEEDS, SHORT, arw_table, association, auc, cofinding_effect, key, load_chexpert,
                    logits, others, report, split, youden)

T = 'Edema'
ARW = {'Cardiomegaly': [0, .25, .5, 1, 2.5], 'Pneumonia': [1, 2.5]}
LONG = {v: k for k, v in SHORT.items()}


def shifted_fpr(pred, y, heart, male, s=.5):
    """FPR when edema-negative weight moves towards heart findings (21% -> 60%), within each sex."""
    w = np.ones(len(y))
    for m in (0, 1):
        sel = (y == 0) & (male == m)
        w[sel] = (1 - s) + s*heart[sel]/heart[sel].mean()
    return np.sum(w[y == 0]*pred[y == 0])/np.sum(w[y == 0])


def association_experiment(df):
    rows = []
    for seed in SEEDS:
        tr, va, te = split(df, seed).values()
        y, k = te[T].to_numpy(), key(te, others(T))
        heart = te[HEART].max(axis=1).to_numpy()
        for c, Ls in ARW.items():
            runs = [(f'binary_{T}', association(tr, T, c))] + [(f'arw_{T}_{SHORT[c]}_{L:g}', L) for L in Ls]
            for name, L in runs:
                if not os.path.exists(f'{RUNS}/{name}/seed_{seed}'):
                    continue
                sv, s = logits(name, seed, T)
                pred = (s >= youden(sv, va[T])).astype(float)
                has = te[c].to_numpy() == 1
                e = cofinding_effect(pred, y, te, T, c)
                rows.append(dict(cofinding=c, model=name, seed=seed, L=L, auc=auc(y, s), tpr=pred[y == 1].mean(),
                                 fpr=pred[y == 0].mean(), c_only_fpr=pred[(y == 0) & (k == SHORT[c])].mean(),
                                 c_only_tpr=pred[(y == 1) & (k == SHORT[c])].mean(), dfpr=e['fpr'], dtpr=e['tpr'],
                                 with_c_tpr=pred[(y == 1) & has].mean(), with_c_fpr=pred[(y == 0) & has].mean(),
                                 auc_with_c=auc(y[has], s[has]), auc_without_c=auc(y[~has], s[~has]),
                                 shift_fpr_rise=shifted_fpr(pred, y, heart, te.male.to_numpy()) - pred[y == 0].mean()))
    report(rows, ['cofinding', 'model'])


def bayes_experiment(df):
    rows = []
    for seed in SEEDS:
        tr, va, te = split(df, seed).values()
        for run in sorted(os.listdir(RUNS)):
            if not (run.startswith('arw_') and os.path.exists(f'{RUNS}/{run}/seed_{seed}')):
                continue
            _, t, c, L = run.split('_')
            c, L = LONG[c], float(L)
            y, yv = te[t].to_numpy(), va[t].to_numpy()
            # q_y(x) = P(C=1 | x, Y=y): multi-label C logit, Platt-calibrated on validation images of class y
            cv, ct = logits('multilabel', seed, c)
            q = {}
            for k in (0, 1):
                f = LogisticRegression(C=1e6).fit(cv[yv == k, None], va[c].to_numpy()[yv == k])
                q[k] = f.predict_proba(cv[:, None])[:, 1], f.predict_proba(ct[:, None])[:, 1]
            w = arw_table(tr, t, c, L)
            shift = lambda i: np.log((q[1][i]*w[3] + (1 - q[1][i])*w[2])/(q[0][i]*w[1] + (1 - q[0][i])*w[0]))
            bv, bt = logits(f'binary_{t}', seed, t)
            models = {'binary': (bv, bt), 'predicted': (bv + shift(0), bt + shift(1)), 'observed': logits(run, seed, t)}
            r = dict(target=t, cofinding=c, L=L, seed=seed)
            for tag, (sv, s) in models.items():
                e = cofinding_effect((s >= youden(sv, yv)).astype(float), y, te, t, c)
                r |= {f'dfpr_{tag}': e['fpr'], f'dtpr_{tag}': e['tpr']}
            rows.append(r)
    report(rows, ['target', 'cofinding', 'L'])


if __name__ == '__main__':
    df = load_chexpert()
    association_experiment(df)
    bayes_experiment(df)
