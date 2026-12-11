import os
from pathlib import Path
import numpy as np
import pandas as pd

CHEXPERT = Path(os.environ.get('CHEXPERT_DIR', 'data/chexpert'))
NIH = Path(os.environ.get('NIH_DIR', 'data/nih'))
UNCERTAIN = int(os.environ.get('UNCERTAIN', 1))          # value of uncertain (-1) labels: 1 (main) or 0 (ablation)
RUNS = Path(os.environ.get('RUNS_DIR', 'runs')) / ('' if UNCERTAIN else 'uzeros')
RESULTS = Path(os.environ.get('RESULTS_DIR', 'results')) / ('' if UNCERTAIN else 'uzeros')
SEEDS = [42, 123, 456, 789, 1024]

LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other',
          'Fracture', 'Support Devices']
FINDINGS = [n for n in LABELS if n not in ('No Finding', 'Support Devices')]
HEART = ['Cardiomegaly', 'Enlarged Cardiomediastinum']
SHORT = {'Enlarged Cardiomediastinum': 'ECM', 'Cardiomegaly': 'CM', 'Lung Opacity': 'LO', 'Lung Lesion': 'LL',
         'Edema': 'Ed', 'Consolidation': 'Cons', 'Pneumonia': 'Pn', 'Atelectasis': 'Atel', 'Pneumothorax': 'PTX',
         'Pleural Effusion': 'PE', 'Pleural Other': 'PO', 'Fracture': 'Fx'}
LONG = {v: k for k, v in SHORT.items()}


def load_chexpert():
    df = pd.read_csv(CHEXPERT/'train.csv')
    df['patient_id'] = df.Path.str.split('/').str[2]
    df = df[df.Sex.isin(['Male', 'Female'])].reset_index(drop=True)
    for n in LABELS:
        df[n] = df[n].fillna(0).replace(-1, UNCERTAIN).astype(int)
    df['view'] = np.where(df['Frontal/Lateral'] == 'Lateral', 'Lateral', df['AP/PA'].fillna('Other'))
    df['male'] = (df.Sex == 'Male').astype(int)
    return df


def split(df, seed):
    """Patient-disjoint 70/15/15 split; patients in order of first appearance."""
    patients = df.patient_id.unique()
    order = np.random.RandomState(seed).permutation(patients)
    n_tr, n_va = int(.70*len(order)), int(.15*len(order))
    ids = {'train': order[:n_tr], 'val': order[n_tr:n_tr + n_va], 'test': order[n_tr + n_va:]}
    return {k: df[df.patient_id.isin(v)].reset_index(drop=True) for k, v in ids.items()}


def others(target):
    return [n for n in FINDINGS if n != target]


def key(d, names):
    """Exact set of recorded findings among `names`, e.g. 'CM + PE' ('' = none)."""
    m = d[names].to_numpy()
    return np.array([' + '.join(SHORT[n] for n, v in zip(names, r) if v) for r in m])


def profile(d, target):
    return key(d, others(target))


def label_group(d, target, c):
    return (2*d[target].to_numpy() + d[c].to_numpy()).astype(np.int64)


def run_dir(name, seed):
    return RUNS/name/f'seed_{seed}'


def load_logits(name, seed, output):
    with np.load(run_dir(name, seed)/'features.npz') as z:
        j = list(z['output_names']).index(output)
        return z['val_logits'][:, j].astype(float), z['test_logits'][:, j].astype(float)


def exists(name, seed):
    return (run_dir(name, seed)/'features.npz').exists()
