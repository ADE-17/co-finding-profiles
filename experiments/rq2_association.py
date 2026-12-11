"""RQ2: binary edema models trained with ARW(L) for CM (and pneumonia), evaluated on the unchanged test split.
Also the simulated shift (heart-related share of edema-negative test images 21% -> 60%)."""
import numpy as np
import pandas as pd
from cofind.data import HEART, RESULTS, SEEDS, SHORT, exists, load_chexpert, load_logits, profile, split
from cofind.metrics import auc, cofinding_effect, shifted_fpr, summarise, youden
from cofind.weights import association

T = 'Edema'
SETTINGS = {'Cardiomegaly': [0, .25, .5, 1, 2.5], 'Pneumonia': [1, 2.5]}


def evaluate(parts, name, seed, c):
    va, te = parts['val'], parts['test']
    sv, s = load_logits(name, seed, T)
    y, k = te[T].to_numpy(), profile(te, T)
    pred = (s >= youden(sv, va[T].to_numpy())).astype(float)
    has_c = te[c].to_numpy() == 1
    heart = te[HEART].max(axis=1).to_numpy() == 1
    e = cofinding_effect(pred, y, te, T, c)
    return dict(auc=auc(y, s), tpr=pred[y == 1].mean(), fpr=pred[y == 0].mean(),
                c_only_fpr=pred[(y == 0) & (k == SHORT[c])].mean(), c_only_tpr=pred[(y == 1) & (k == SHORT[c])].mean(),
                with_c_tpr=pred[(y == 1) & has_c].mean(), with_c_fpr=pred[(y == 0) & has_c].mean(),
                auc_with_c=auc(y[has_c], s[has_c]), auc_without_c=auc(y[~has_c], s[~has_c]),
                dtpr=e['tpr'], dfpr=e['fpr'],
                shift_fpr_rise=shifted_fpr(pred, y, heart, te.male.to_numpy()) - pred[y == 0].mean())


def main():
    df = load_chexpert()
    rows = []
    for seed in SEEDS:
        parts = split(df, seed)
        for c, Ls in SETTINGS.items():
            runs = [(f'binary_{T}', association(parts['train'], T, c), 'original')]
            runs += [(f'arw_{T}_{SHORT[c]}_{L:g}', L, 'ARW') for L in Ls]
            runs += [(f'prw_{T}', np.nan, 'PRW')]
            for name, L, kind in runs:
                if exists(name, seed):
                    rows.append(dict(cofinding=c, run=name, model=kind, seed=seed, L=L, **evaluate(parts, name, seed, c)))
    per = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS/'rq2_association_per_seed.csv', index=False)
    out = summarise(per, ['cofinding', 'run', 'model'])
    out.to_csv(RESULTS/'rq2_association.csv', index=False)
    pd.set_option('display.width', 250)
    print(out[['cofinding', 'run', 'runs'] + [c for c in out if c.endswith('_mean')]].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
