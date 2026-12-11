"""Ablation: evaluate the same models only on the first study of each test patient (no retraining)."""
import numpy as np
import pandas as pd
from cofind.data import RESULTS, SEEDS, exists, load_chexpert, load_logits, profile, split
from cofind.metrics import auc, cofinding_effect, summarise, youden

T, C = 'Edema', 'Cardiomegaly'
MODELS = ['binary_Edema', 'arw_Edema_CM_1', 'arw_Edema_CM_2.5', 'prw_Edema']


def first_study(d):
    s = d.Path.str.split('/').str[3].str.replace('study', '').astype(int)
    return (s == s.groupby(d.patient_id).transform('min')).to_numpy()


def main():
    df = load_chexpert()
    rows = []
    for seed in SEEDS:
        p = split(df, seed)
        va, te = p['val'], p['test']
        for name in [m for m in MODELS if exists(m, seed)]:
            sv, s = load_logits(name, seed, T)
            pred = (s >= youden(sv, va[T].to_numpy())).astype(float)
            for subset, m in (('all', np.ones(len(te), bool)), ('first study', first_study(te))):
                d, y, k = te[m].reset_index(drop=True), te[T].to_numpy()[m], profile(te[m], T)
                e = cofinding_effect(pred[m], y, d, T, C)
                rows.append(dict(seed=seed, model=name, subset=subset, n=int(m.sum()), auc=auc(y, s[m]),
                                 tpr=pred[m][y == 1].mean(), tpr_alone=pred[m][(y == 1) & (k == '')].mean(),
                                 dtpr=e['tpr'], dfpr=e['fpr']))
    per = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS/'ablation_first_study_per_seed.csv', index=False)
    out = summarise(per, ['subset', 'model'])
    out.to_csv(RESULTS/'ablation_first_study.csv', index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
