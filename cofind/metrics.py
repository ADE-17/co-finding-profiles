import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from .data import key, others

MIN_EFFECT = 20   # images with and without C per stratum (Eq. 2)
MIN_AUC = 30      # images per class for a within-profile AUROC


def auc(y, s, w=None):
    return roc_auc_score(y, s, sample_weight=w) if len(np.unique(y)) == 2 else np.nan


def youden(s, y, w=None):
    fpr, tpr, thr = roc_curve(y, s, sample_weight=w)
    return thr[np.argmax(tpr - fpr)]


def standardise(v, c, rest, min_n=MIN_EFFECT):
    """Eq. 2: mean of v(k + C) - v(k) over strata k of the other findings, weighted by the count with C."""
    tot, w = 0., 0
    for r in np.unique(rest[c]):
        a, b = v[c & (rest == r)], v[~c & (rest == r)]
        if len(a) >= min_n and len(b) >= min_n:
            tot, w = tot + len(a)*(a.mean() - b.mean()), w + len(a)
    return (tot/w if w else np.nan), w/max(c.sum(), 1)


def cofinding_effect(v, y, d, target, c):
    """Delta_C TPR and Delta_C FPR (or of any per-image value v)."""
    cc = d[c].to_numpy() == 1
    rest = key(d, [n for n in others(target) if n != c])
    return {lab: standardise(v[y == cls].astype(float), cc[y == cls], rest[y == cls])[0]
            for cls, lab in ((1, 'tpr'), (0, 'fpr'))}


def variation(v, g):
    """sum_k P(k) |r_k - r| over groups g."""
    d = pd.DataFrame(dict(v=v, g=g)).groupby('g').v.agg(['mean', 'size'])
    return float(np.average(np.abs(d['mean'] - np.average(d['mean'], weights=d['size'])), weights=d['size']))


def shifted_fpr(pred, y, has, strata, s=.5):
    """FPR after moving a share s of the negatives' weight onto images with `has` (within each stratum, here sex)."""
    w = np.ones(len(y))
    for v in np.unique(strata):
        m = (y == 0) & (strata == v)
        w[m] = (1 - s) + s*has[m]/has[m].mean()
    neg = y == 0
    return np.sum(w[neg]*pred[neg])/np.sum(w[neg])


def summarise(per_seed, by):
    """Mean and SD over runs of every numeric column."""
    cols = [c for c in per_seed.select_dtypes('number').columns if c != 'seed']
    g = per_seed.groupby(by, sort=False)[cols]
    return g.mean().add_suffix('_mean').join(g.std().add_suffix('_sd')).join(g.size().rename('runs')).reset_index()
