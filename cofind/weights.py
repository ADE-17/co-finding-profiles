import numpy as np
import pandas as pd
from .data import HEART, label_group, others, profile


def association(d, target, c, w=None):
    """L = P_w(Y=1 | C=1) / P_w(Y=1)."""
    w = np.ones(len(d)) if w is None else w
    y, cc = d[target].to_numpy(), d[c].to_numpy() == 1
    return (np.sum(w*y*cc)/np.sum(w*cc))/(np.sum(w*y)/np.sum(w))


def arw_table(train, target, c, L):
    """w_L(y, c) = P_L(y, c) / P(y, c), keeping P(Y=1) and P(C=1); indexed by group 2y + c."""
    pt, pc = train[target].mean(), train[c].mean()
    p = {(y, v): np.mean(train.loc[train[target] == y, c] == v) for y in (0, 1) for v in (0, 1)}
    n1, n0 = L*pc, (pc - L*pt*pc)/(1 - pt)                       # P_L(C=1 | Y=1), P_L(C=1 | Y=0)
    assert 0 <= n1 < 1 and 0 < n0 < 1
    return np.array([(1 - n0)/p[(0, 0)], n0/p[(0, 1)], (1 - n1)/p[(1, 0)], n1/p[(1, 1)]])


def arw_weights(train, d, target, c, L):
    return arw_table(train, target, c, L)[label_group(d, target, c)].astype(np.float32)


def profile_groups(train, target, min_n=50):
    """Exact profile if the training split has >= min_n images of each class with it,
    else a coarse profile (heart / pleural / lung / other present), else 'rare'."""
    o = others(target)
    sets = [[n for n in g if n in o] for g in
            (HEART, ['Pleural Effusion'], ['Lung Opacity', 'Consolidation', 'Pneumonia', 'Atelectasis'])]
    sets.append([n for n in o if not any(n in g for g in sets)])
    coarse = lambda x: np.array(['coarse ' + ''.join(str(int(v)) for v in r) for r in
                                 np.stack([x[g].max(axis=1).to_numpy() if g else np.zeros(len(x)) for g in sets], 1)])
    y = train[target].to_numpy()

    def ok(k, yy):
        t = pd.crosstab(k, yy)
        return set(t.index[(t.get(0, 0) >= min_n) & (t.get(1, 0) >= min_n)])
    kt = profile(train, target).astype(object)
    exact = ok(kt, y)
    rest = ~np.isin(kt, list(exact))
    coarse_ok = ok(coarse(train)[rest], y[rest])

    def assign(x):
        k, ck = profile(x, target), coarse(x)
        return np.where(np.isin(k, list(exact)), k, np.where(np.isin(ck, list(coarse_ok)), ck, 'rare'))
    return assign


def prw_weights(train, d, target):
    """w(y, k) = P(Y=y) / P(Y=y | K=k) over profile groups; mean 1 on the training split."""
    assign = profile_groups(train, target)
    gt, yt = assign(train), train[target].to_numpy()
    pt = yt.mean()
    table = {}
    for g in np.unique(gt):
        p1 = yt[gt == g].mean()
        table[(1, g)], table[(0, g)] = pt/p1, (1 - pt)/(1 - p1)
    w = lambda x, y: np.array([table[(v, g)] for v, g in zip(y, assign(x))])
    return (w(d, d[target].to_numpy())/w(train, yt).mean()).astype(np.float32)


def jtt_weights(train_logits, y, lam):
    """Images misclassified by the binary model get weight lam."""
    err = (train_logits >= 0) != (y == 1)
    return np.where(err, lam, 1.).astype(np.float32)


def effective_association(group_w, train, target, c):
    """L_m implied by per-group weights w[2y + c]."""
    p = np.bincount(label_group(train, target, c), minlength=4)/len(train)
    pw = group_w*p/np.sum(group_w*p)
    return (pw[3]/(pw[1] + pw[3]))/(pw[2] + pw[3])
