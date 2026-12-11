import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

CHEXPERT = 'data/CheXpert-v1.0-small'
RUNS = 'runs'
UNCERTAIN = 1                       # -1 labels -> 1 (main); 0 for the ablation
SEEDS = [42, 123, 456, 789, 1024]

LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other',
          'Fracture', 'Support Devices']
FINDINGS = [n for n in LABELS if n not in ('No Finding', 'Support Devices')]
HEART = ['Cardiomegaly', 'Enlarged Cardiomediastinum']
SHORT = {'Enlarged Cardiomediastinum': 'ECM', 'Cardiomegaly': 'CM', 'Lung Opacity': 'LO', 'Lung Lesion': 'LL',
         'Edema': 'Ed', 'Consolidation': 'Cons', 'Pneumonia': 'Pn', 'Atelectasis': 'Atel', 'Pneumothorax': 'PTX',
         'Pleural Effusion': 'PE', 'Pleural Other': 'PO', 'Fracture': 'Fx'}


def load_chexpert():
    df = pd.read_csv(f'{CHEXPERT}/train.csv')
    df['patient_id'] = df.Path.str.split('/').str[2]
    df = df[df.Sex.isin(['Male', 'Female'])].reset_index(drop=True)
    for n in LABELS:
        df[n] = df[n].fillna(0).replace(-1, UNCERTAIN).astype(int)
    df['male'] = (df.Sex == 'Male').astype(int)
    return df


def split(df, seed):
    """Patient-disjoint 70/15/15 split."""
    order = np.random.RandomState(seed).permutation(df.patient_id.unique())
    a = int(.70*len(order))
    b = a + int(.15*len(order))
    ids = {'train': order[:a], 'val': order[a:b], 'test': order[b:]}
    return {k: df[df.patient_id.isin(v)].reset_index(drop=True) for k, v in ids.items()}


def others(target):
    return [n for n in FINDINGS if n != target]


def key(d, names):
    """Exact set of recorded findings among `names`, e.g. 'CM + PE' ('' = none)."""
    return np.array([' + '.join(SHORT[n] for n, v in zip(names, r) if v) for r in d[names].to_numpy()])


def group(d, target, c):
    return (2*d[target].to_numpy() + d[c].to_numpy()).astype(np.int64)


# ---------- training weights ----------

def association(d, target, c, w=None):
    """L = P_w(Y=1 | C=1) / P_w(Y=1)."""
    w = np.ones(len(d)) if w is None else w
    y, cc = d[target].to_numpy(), d[c].to_numpy() == 1
    return (np.sum(w*y*cc)/np.sum(w*cc))/(np.sum(w*y)/np.sum(w))


def arw_table(train, target, c, L):
    """ARW: w_L(y, c) = P_L(c | y) / P(c | y), keeping P(Y=1) and P(C=1); indexed by 2y + c."""
    py, pc = train[target].mean(), train[c].mean()
    p = {(y, v): np.mean(train.loc[train[target] == y, c] == v) for y in (0, 1) for v in (0, 1)}
    n1, n0 = L*pc, (pc - L*py*pc)/(1 - py)
    return np.array([(1 - n0)/p[0, 0], n0/p[0, 1], (1 - n1)/p[1, 0], n1/p[1, 1]])


def profile_groups(train, target, min_n=50):
    """PRW groups: exact profile if >= min_n training images per class, else coarse profile, else 'rare'."""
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
    kt = key(train, o)
    exact = ok(kt, y)
    rest = ~np.isin(kt, list(exact))
    coarse_ok = ok(coarse(train)[rest], y[rest])
    return lambda x: np.where(np.isin(key(x, o), list(exact)), key(x, o),
                              np.where(np.isin(coarse(x), list(coarse_ok)), coarse(x), 'rare'))


def prw_weights(train, d, target):
    """PRW: w(y, k) = P(Y=y) / P(Y=y | k), mean 1 on the training split."""
    assign = profile_groups(train, target)
    gt, yt = assign(train), train[target].to_numpy()
    py = yt.mean()
    tab = {}
    for g in np.unique(gt):
        p1 = yt[gt == g].mean()
        tab[1, g], tab[0, g] = py/p1, (1 - py)/(1 - p1)
    w = lambda x, y: np.array([tab[v, g] for v, g in zip(y, assign(x))])
    return (w(d, d[target].to_numpy())/w(train, yt).mean()).astype(np.float32)


# ---------- evaluation ----------

def logits(name, seed, output):
    with np.load(f'{RUNS}/{name}/seed_{seed}/features.npz') as z:
        j = list(z['output_names']).index(output)
        return z['val_logits'][:, j].astype(float), z['test_logits'][:, j].astype(float)


def auc(y, s, w=None):
    return roc_auc_score(y, s, sample_weight=w) if len(np.unique(y)) == 2 else np.nan


def youden(s, y, w=None):
    fpr, tpr, thr = roc_curve(y, s, sample_weight=w)
    return thr[np.argmax(tpr - fpr)]


def effect(v, c, rest, min_n=20):
    """Eq. 2: mean of v(k + C) - v(k) over strata k of the other findings, weighted by the count with C."""
    tot, n = 0., 0
    for r in np.unique(rest[c]):
        a, b = v[c & (rest == r)], v[~c & (rest == r)]
        if len(a) >= min_n and len(b) >= min_n:
            tot, n = tot + len(a)*(a.mean() - b.mean()), n + len(a)
    return tot/n if n else np.nan


def cofinding_effect(pred, y, d, target, c):
    """Delta_C TPR and Delta_C FPR."""
    cc = d[c].to_numpy() == 1
    rest = key(d, [n for n in others(target) if n != c])
    return {lab: effect(pred[y == k], cc[y == k], rest[y == k]) for k, lab in ((1, 'tpr'), (0, 'fpr'))}


def report(rows, by):
    """Print mean (SD) over runs."""
    d = pd.DataFrame(rows)
    g = d.drop(columns='seed').groupby(by, sort=False)
    print((g.mean().round(3).astype(str) + ' (' + g.std().round(3).astype(str) + ')').to_string(), '\n')
