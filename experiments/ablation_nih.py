"""Ablation: zero-shot transfer of the CheXpert-trained edema models to NIH ChestX-ray14.

python -m experiments.ablation_nih subset            # build NIH_DIR/subset.csv
python -m experiments.ablation_nih score <run> <seed>
python -m experiments.ablation_nih evaluate
"""
import sys
import numpy as np
import pandas as pd
from cofind.data import NIH, RESULTS, SEEDS, run_dir
from cofind.metrics import standardise, summarise, youden

T = 'Edema'
LABELS = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
          'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia']
KEEP, N_REST = ['Edema', 'Cardiomegaly', 'Pneumonia'], 12000
MODELS = ['binary_Edema', 'arw_Edema_CM_1', 'arw_Edema_CM_2.5', 'prw_Edema']


def subset():
    """All images with edema, CM or pneumonia, plus 12,000 random others (seed 0); p_sample for reweighting."""
    d = pd.read_csv(NIH/'Data_Entry_2017.csv').sort_values('Image Index').reset_index(drop=True)
    for n in LABELS:
        d[n] = d['Finding Labels'].str.split('|').map(lambda s: n in s).astype(int)
    print('edema prevalence:', round(d[T].mean(), 4))
    keep = d[KEEP].max(axis=1) == 1
    rest = np.flatnonzero(~keep)
    pick = np.random.default_rng(0).choice(rest, N_REST, replace=False)
    d['p_sample'] = np.where(keep, 1., N_REST/len(rest))
    d = d[keep | d.index.isin(pick)].rename(columns={'Image Index': 'image'})
    d[['image', 'p_sample'] + LABELS].to_csv(NIH/'subset.csv', index=False)


def score(name, seed):
    import torch
    from torch.utils.data import DataLoader
    from PIL import Image
    from cofind.train import TF, load
    d = pd.read_csv(NIH/'subset.csv')
    paths = {p.name: p for p in NIH.rglob('*.png')}
    with np.load(run_dir(name, seed)/'features.npz') as z:
        names = z['output_names']
    model, head = load(run_dir(name, seed)/'best.pt', len(names))
    model.eval()
    head.eval()
    out = []
    with torch.inference_mode():
        for x in DataLoader([paths[i] for i in d.image], batch_size=128, num_workers=5,
                            collate_fn=lambda b: torch.stack([TF(Image.open(p).convert('RGB')) for p in b])):
            out.append(head(model(x.cuda().to(memory_format=torch.channels_last)).float()).float().cpu())
    np.savez(run_dir(name, seed)/'nih.npz', logits=torch.cat(out).numpy(), output_names=names, image=d.image.to_numpy(str))


def evaluate():
    d = pd.read_csv(NIH/'subset.csv')
    y, w = d[T].to_numpy(), 1/d.p_sample.to_numpy()
    cm, neg, pos = d.Cardiomegaly.to_numpy() == 1, y == 0, y == 1
    rest = d[[n for n in LABELS if n not in (T, 'Cardiomegaly')]].astype(str).agg(''.join, axis=1).to_numpy()
    rows = []
    for seed in SEEDS:
        for name in MODELS:
            path = run_dir(name, seed)/'nih.npz'
            if not path.exists():
                continue
            with np.load(path) as z:
                s = z['logits'][:, list(z['output_names']).index(T)].astype(float)
            pred = (s >= youden(s, y, w)).astype(float)
            rows.append(dict(seed=seed, model=name, dfpr=standardise(pred[neg], cm[neg], rest[neg])[0],
                             dtpr=standardise(pred[pos], cm[pos], rest[pos])[0]))
    per = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS/'ablation_nih_per_seed.csv', index=False)
    out = summarise(per, ['model'])
    out.to_csv(RESULTS/'ablation_nih.csv', index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    {'subset': subset, 'score': lambda: score(sys.argv[2], int(sys.argv[3])), 'evaluate': evaluate}[sys.argv[1]]()
