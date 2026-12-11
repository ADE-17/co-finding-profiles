"""RQ1: per-profile evaluation (Table 1), co-finding effects for three targets (Table 1b), CM linear probe."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from cofind.data import RESULTS, SEEDS, exists, load_chexpert, load_logits, profile, run_dir, split
from cofind.metrics import MIN_AUC, auc, cofinding_effect, summarise, variation, youden
from cofind.weights import association, profile_groups

T = 'Edema'
PROFILES = ['All', '', 'CM', 'CM + PE', 'CM + LO', 'Any CM or ECM', 'ECM', 'PE', 'LO', 'LO + PE', 'PTX', 'PTX + PE']
TARGETS = {'Edema': ['Cardiomegaly', 'Pleural Effusion', 'Lung Opacity', 'Pneumonia', 'Pneumothorax'],
           'Cardiomegaly': ['Edema', 'Pleural Effusion', 'Lung Opacity', 'Pneumonia', 'Pneumothorax'],
           'Atelectasis': ['Cardiomegaly', 'Edema', 'Pleural Effusion', 'Lung Opacity', 'Pneumonia', 'Pneumothorax']}


def select(k, name):
    if name == 'All':
        return np.ones(len(k), bool)
    if name == 'Any CM or ECM':
        return np.array([bool({'CM', 'ECM'} & set(x.split(' + '))) for x in k])
    return k == name


def profile_rows(parts, model, output, seed, rng):
    tr, va, te = parts['train'], parts['val'], parts['test']
    sv, s = load_logits(model, seed, output)
    y, k = te[T].to_numpy(), profile(te, T)
    pred = (s >= youden(sv, va[T].to_numpy())).astype(float)
    rows = []
    for name in PROFILES:
        m = select(k, name)
        pos, neg = m & (y == 1), m & (y == 0)
        rows.append(dict(model=model, seed=seed, profile=name or 'No other finding', n_pos=pos.sum(), n_neg=neg.sum(),
                         tpr=pred[pos].mean(), fpr=pred[neg].mean(),
                         auc_k=auc(y[m], s[m]) if min(pos.sum(), neg.sum()) >= MIN_AUC else np.nan))
    g = profile_groups(tr, T)(te)
    summary = dict(model=model, seed=seed, **{f'cm_d{lab}': v for lab, v in cofinding_effect(pred, y, te, T, 'Cardiomegaly').items()})
    for cls, lab in ((1, 'tpr'), (0, 'fpr')):
        m = y == cls
        floor = np.mean([variation(rng.permutation(pred[m]), g[m]) for _ in range(20)])
        summary[f'variation_{lab}'] = variation(pred[m], g[m]) - floor
    return rows, summary


def cm_probe(parts, model, seed):
    """Linear-probe AUROC for CM on standardised penultimate features (fit on val, scored on test)."""
    with np.load(run_dir(model, seed)/'features.npz') as z:
        xv, xt = z['val_features'].astype(float), z['test_features'].astype(float)
    mu, sd = xv.mean(0), xv.std(0) + 1e-6
    p = LogisticRegression(C=0.05, max_iter=2000).fit((xv - mu)/sd, parts['val'].Cardiomegaly)
    return auc(parts['test'].Cardiomegaly.to_numpy(), p.decision_function((xt - mu)/sd))


def target_rows(parts, target, seed):
    """Target alone (binary and multi-label) and co-finding effects (binary) for one target."""
    tr, va, te = parts['train'], parts['val'], parts['test']
    y, alone = te[target].to_numpy(), profile(te, target) == ''
    pred = {}
    for model in (f'binary_{target}', 'multilabel'):
        sv, s = load_logits(model, seed, target)
        pred[model] = (s >= youden(sv, va[target].to_numpy())).astype(float)
    out = [dict(target=target, model=m, seed=seed, cofinding='Target alone',
                tpr_all=p[y == 1].mean(), fpr_all=p[y == 0].mean(),
                tpr_alone=p[(y == 1) & alone].mean(), fpr_alone=p[(y == 0) & alone].mean()) for m, p in pred.items()]
    for c in TARGETS[target]:
        e = cofinding_effect(pred[f'binary_{target}'], y, te, target, c)
        out.append(dict(target=target, model=f'binary_{target}', seed=seed, cofinding=c,
                        L=association(tr, target, c), dtpr=e['tpr'], dfpr=e['fpr']))
    return out


def main():
    df = load_chexpert()
    rows, summ, targets = [], [], []
    for seed in SEEDS:
        parts = split(df, seed)
        rng = np.random.default_rng(seed)
        for model, output in ((f'binary_{T}', T), ('multilabel', T)):
            if exists(model, seed):
                r, s = profile_rows(parts, model, output, seed, rng)
                rows += r
                summ.append(s | dict(cm_probe_auc=cm_probe(parts, model, seed)))
        targets += [r for t in TARGETS if exists(f'binary_{t}', seed) for r in target_rows(parts, t, seed)]
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, d, by in (('rq1_profiles', rows, ['model', 'profile']), ('rq1_summary', summ, ['model']),
                        ('rq1_targets', targets, ['target', 'model', 'cofinding'])):
        d = pd.DataFrame(d)
        d.to_csv(RESULTS/f'{name}_per_seed.csv', index=False)
        out = summarise(d, by)
        out.to_csv(RESULTS/f'{name}.csv', index=False)
        print(out.round(3).to_string(index=False), '\n')


if __name__ == '__main__':
    main()
