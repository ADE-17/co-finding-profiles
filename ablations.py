"""Ablations of RQ2/RQ3 (binary, ARW L=1 and 2.5, PRW):
(a) first study of each test patient; (b) zero-shot transfer to NIH ChestX-ray14.
Uncertain labels as negative: set UNCERTAIN = 0 and RUNS = 'runs_uzeros' in common.py, retrain, rerun rq2.py.
The simulated shift (more heart-failure patients) is in rq2.py."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from common import RUNS, SEEDS, auc, cofinding_effect, effect, key, load_chexpert, logits, others, report, split, youden

T, C = 'Edema', 'Cardiomegaly'
MODELS = ['binary_Edema', 'arw_Edema_CM_1', 'arw_Edema_CM_2.5', 'prw_Edema']
NIH = 'data/nih'                                     # Data_Entry_2017.csv and images/*.png
NIH_LABELS = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
              'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia']


def first_study(df):
    rows = []
    for seed in SEEDS:
        _, va, te = split(df, seed).values()
        study = te.Path.str.split('/').str[3].str.replace('study', '').astype(int)
        first = (study == study.groupby(te.patient_id).transform('min')).to_numpy()
        d, y = te[first].reset_index(drop=True), te[T].to_numpy()[first]
        for m in MODELS:
            sv, s = logits(m, seed, T)
            pred = (s >= youden(sv, va[T])).astype(float)[first]
            e = cofinding_effect(pred, y, d, T, C)
            rows.append(dict(model=m, seed=seed, auc=auc(y, s[first]), tpr=pred[y == 1].mean(),
                             tpr_alone=pred[(y == 1) & (key(d, others(T)) == '')].mean(), dfpr=e['fpr'], dtpr=e['tpr']))
    report(rows, ['model'])


def nih_subset():
    """All images with edema, CM or pneumonia + 12,000 random others (seed 0); p_sample to reweight to the population."""
    d = pd.read_csv(f'{NIH}/Data_Entry_2017.csv').sort_values('Image Index').reset_index(drop=True)
    for n in NIH_LABELS:
        d[n] = d['Finding Labels'].str.split('|').map(lambda s: n in s).astype(int)
    keep = d[['Edema', 'Cardiomegaly', 'Pneumonia']].max(axis=1) == 1
    rest = np.flatnonzero(~keep)
    pick = np.random.default_rng(0).choice(rest, 12000, replace=False)
    d['p_sample'] = np.where(keep, 1., 12000/len(rest))
    return d[keep | d.index.isin(pick)].reset_index(drop=True)


@torch.no_grad()
def nih_logits(name, seed, images):
    from train import TF, load
    model, head = load(f'{RUNS}/{name}/seed_{seed}/best.pt', 1)
    model.eval(), head.eval()
    out = []
    for i in range(0, len(images), 128):
        x = torch.stack([TF(Image.open(f'{NIH}/images/{p}').convert('RGB')) for p in images[i:i + 128]])
        out.append(head(model(x.cuda())).float().cpu())
    return torch.cat(out).numpy()[:, 0]


def nih():
    d = nih_subset()
    y, w = d[T].to_numpy(), 1/d.p_sample.to_numpy()
    cm, rest = d.Cardiomegaly.to_numpy() == 1, d[[n for n in NIH_LABELS if n not in (T, C)]].astype(str).agg(''.join, axis=1).to_numpy()
    rows = []
    for seed in SEEDS:
        for m in MODELS:
            s = nih_logits(m, seed, d['Image Index'].tolist())
            pred = (s >= youden(s, y, w)).astype(float)          # threshold: weighted Youden on NIH
            rows.append(dict(model=m, seed=seed, dfpr=effect(pred[y == 0], cm[y == 0], rest[y == 0]),
                             dtpr=effect(pred[y == 1], cm[y == 1], rest[y == 1])))
    report(rows, ['model'])


if __name__ == '__main__':
    first_study(load_chexpert())
    nih()
