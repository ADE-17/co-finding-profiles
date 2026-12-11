"""RQ1: per-profile evaluation of the binary and multi-label edema models; co-finding effects for three targets."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import (RUNS, SEEDS, association, auc, cofinding_effect, key, load_chexpert, logits, others,
                    profile_groups, report, split, youden)

T = 'Edema'
PROFILES = ['All', '', 'CM', 'CM + PE', 'CM + LO', 'Any CM or ECM', 'ECM', 'PE', 'LO', 'LO + PE', 'PTX', 'PTX + PE']
COFINDINGS = {'Edema': ['Cardiomegaly', 'Pleural Effusion', 'Lung Opacity', 'Pneumonia', 'Pneumothorax'],
              'Cardiomegaly': ['Edema', 'Pleural Effusion', 'Lung Opacity', 'Pneumonia', 'Pneumothorax'],
              'Atelectasis': ['Cardiomegaly', 'Edema', 'Pleural Effusion', 'Lung Opacity', 'Pneumonia', 'Pneumothorax']}


def variation(v, g):
    """sum_k P(k) |r_k - r| over profile groups."""
    d = pd.DataFrame(dict(v=v, g=g)).groupby('g').v.agg(['mean', 'size'])
    return np.average(np.abs(d['mean'] - np.average(d['mean'], weights=d['size'])), weights=d['size'])


def cm_probe(model, seed, va, te):
    """Linear-probe AUROC for CM on the model's standardised penultimate features."""
    with np.load(f'{RUNS}/{model}/seed_{seed}/features.npz') as z:
        xv, xt = z['val_features'].astype(float), z['test_features'].astype(float)
    mu, sd = xv.mean(0), xv.std(0) + 1e-6
    p = LogisticRegression(C=0.05, max_iter=2000).fit((xv - mu)/sd, va.Cardiomegaly)
    return auc(te.Cardiomegaly, p.decision_function((xt - mu)/sd))


def main():
    df = load_chexpert()
    profiles, models, targets = [], [], []
    for seed in SEEDS:
        tr, va, te = split(df, seed).values()
        y, k = te[T].to_numpy(), key(te, others(T))
        g = profile_groups(tr, T)(te)
        rng = np.random.default_rng(seed)
        for model in (f'binary_{T}', 'multilabel'):
            sv, s = logits(model, seed, T)
            pred = (s >= youden(sv, va[T])).astype(float)
            for name in PROFILES:
                m = (np.ones(len(k), bool) if name == 'All' else
                     np.array([bool({'CM', 'ECM'} & set(x.split(' + '))) for x in k]) if name == 'Any CM or ECM' else k == name)
                pos, neg = m & (y == 1), m & (y == 0)
                profiles.append(dict(model=model, profile=name or 'No other finding', seed=seed, n_pos=pos.sum(),
                                     n_neg=neg.sum(), tpr=pred[pos].mean(), fpr=pred[neg].mean(),
                                     auc_k=auc(y[m], s[m]) if min(pos.sum(), neg.sum()) >= 30 else np.nan))
            e = cofinding_effect(pred, y, te, T, 'Cardiomegaly')
            r = dict(model=model, seed=seed, cm_dtpr=e['tpr'], cm_dfpr=e['fpr'], cm_probe_auc=cm_probe(model, seed, va, te))
            for cls, lab in ((1, 'tpr'), (0, 'fpr')):     # variation above shuffled decisions
                m = y == cls
                r[f'variation_{lab}'] = variation(pred[m], g[m]) - np.mean([variation(rng.permutation(pred[m]), g[m]) for _ in range(20)])
            models.append(r)
        for t, cs in COFINDINGS.items():                  # three runs (seeds 42, 123, 456)
            if seed not in (42, 123, 456):
                continue
            yt, alone = te[t].to_numpy(), key(te, others(t)) == ''
            sv, s = logits(f'binary_{t}', seed, t)
            pred = (s >= youden(sv, va[t])).astype(float)
            targets.append(dict(target=t, cofinding='Target alone', seed=seed, L=np.nan,
                                dtpr=pred[(yt == 1) & alone].mean() - pred[yt == 1].mean(),
                                dfpr=pred[(yt == 0) & alone].mean() - pred[yt == 0].mean()))
            for c in cs:
                e = cofinding_effect(pred, yt, te, t, c)
                targets.append(dict(target=t, cofinding=c, seed=seed, L=association(tr, t, c), dtpr=e['tpr'], dfpr=e['fpr']))
    report(profiles, ['model', 'profile'])
    report(models, ['model'])
    report(targets, ['target', 'cofinding'])


if __name__ == '__main__':
    main()
