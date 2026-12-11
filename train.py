"""Train one model; saves best.pt and features.npz (val/test features and logits) in runs/<name>/seed_<seed>/.

python train.py binary     --target Edema --seed 42
python train.py multilabel --seed 42
python train.py arw        --target Edema --cofinding Cardiomegaly --L 1 --seed 42
python train.py prw        --target Edema --seed 42
python train.py groupdro   --target Edema --cofinding Cardiomegaly --seed 42
python train.py jtt        --target Edema --lam 6 --seed 42        # needs the binary model of the same seed
python train.py cmmd       --target Edema --cofinding Cardiomegaly --alpha 1 --seed 42
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from common import CHEXPERT, LABELS, RUNS, SHORT, arw_table, group, load_chexpert, prw_weights, split

EPOCHS, PATIENCE, BATCH, LR, WD, DRO_STEP = 30, 7, 32, 1e-4, 1e-5, 0.01
TF = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torchvision.models.densenet121(weights='DEFAULT').features

    def forward(self, x):
        return nn.functional.adaptive_avg_pool2d(nn.functional.relu(self.features(x)), 1).flatten(1)


class CXR(Dataset):
    def __init__(self, d, y, w, g):
        self.paths = [f"{CHEXPERT}/{p.split('/', 1)[1]}" for p in d.Path]
        self.y, self.w, self.g = torch.tensor(y, dtype=torch.float32), torch.tensor(w, dtype=torch.float32), torch.tensor(g)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert('RGB')), self.y[i], self.w[i], self.g[i]


def mmd(f, g):
    """sum_y unbiased RBF MMD^2 between features with and without C within class y (median bandwidth)."""
    d2 = torch.cdist(f, f).pow(2)
    k = torch.exp(-d2/d2.detach().median().clamp(min=1e-6))
    within = lambda m: (k[m][:, m].sum() - m.sum())/(m.sum()*(m.sum() - 1))
    out = f.new_zeros(())
    for y in (0, 1):
        a, b = g == 2*y + 1, g == 2*y
        if a.sum() >= 2 and b.sum() >= 2:
            out = out + within(a) + within(b) - 2*k[a][:, b].mean()
    return out


def run_epoch(model, head, dl, args, opt=None, dro=None):
    """One pass over dl; trains if opt is given. Returns the validation criterion (or train loss) and logits."""
    train = opt is not None
    model.train(train), head.train(train)
    bce = nn.BCEWithLogitsLoss(reduction='none')
    total, n, out = 0., 0, []
    gsum, gcnt = torch.zeros(4).cuda(), torch.zeros(4).cuda()
    with torch.set_grad_enabled(train):
        for x, y, w, g in dl:
            x, y, w, g = x.cuda(), y.cuda(), w.cuda(), g.cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                f = model(x)
                z = head(f).float()
            per = bce(z, y).mean(1)
            if args.method == 'groupdro':
                onehot = nn.functional.one_hot(g, 4).float()
                gl = onehot.T @ per/onehot.sum(0).clamp(min=1)
                gsum, gcnt = gsum + (onehot.T @ per).detach(), gcnt + onehot.sum(0)
                if train:
                    dro['q'] = dro['q']*torch.exp(DRO_STEP*gl.detach())
                    dro['q'] /= dro['q'].sum()
                    dro['q_sum'] += dro['q']
                    dro['steps'] += 1
                loss = (dro['q']*gl).sum()
            else:
                loss = (per*w).mean()
                if args.method == 'cmmd' and train:
                    loss = loss + args.alpha*mmd(f.float(), g)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            else:
                out.append(z.cpu())
            total, n = total + loss.item()*len(x), n + len(x)
    if args.method == 'groupdro' and not train:
        return (gsum/gcnt.clamp(min=1)).max().item(), torch.cat(out).numpy()   # worst-group validation loss
    return total/n, (torch.cat(out).numpy() if out else None)


@torch.no_grad()
def features(model, head, d):
    model.eval(), head.eval()
    dl = DataLoader(CXR(d, np.zeros((len(d), 1)), np.ones(len(d)), np.zeros(len(d), int)), batch_size=128, num_workers=6)
    f = torch.cat([model(x.cuda()).float().cpu() for x, *_ in dl])
    return f.half().numpy(), head(f.cuda()).cpu().numpy()


def load(path, n_out):
    ck = torch.load(path)
    model, head = Backbone().cuda(), nn.Linear(1024, n_out).cuda()
    model.load_state_dict(ck['model'])
    head.load_state_dict(ck['head'])
    return model, head


def main():
    p = argparse.ArgumentParser()
    p.add_argument('method', choices=['binary', 'multilabel', 'arw', 'prw', 'groupdro', 'jtt', 'cmmd'])
    p.add_argument('--target', default='Edema')
    p.add_argument('--cofinding', default='Cardiomegaly')
    p.add_argument('--L', type=float, default=1.)
    p.add_argument('--lam', type=float, default=6.)
    p.add_argument('--alpha', type=float, default=1.)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    c, t = SHORT.get(args.cofinding), args.target
    name = {'binary': f'binary_{t}', 'multilabel': 'multilabel', 'prw': f'prw_{t}', 'arw': f'arw_{t}_{c}_{args.L:g}',
            'groupdro': f'groupdro_{t}_{c}', 'jtt': f'jtt_{t}_{args.lam:g}', 'cmmd': f'cmmd_{t}_{c}_{args.alpha:g}'}[args.method]
    out = f'{RUNS}/{name}/seed_{args.seed}'
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    parts = split(load_chexpert(), args.seed)
    tr = parts['train']
    outputs = LABELS if args.method == 'multilabel' else [t]
    data = {}
    for s in ('train', 'val'):
        d = parts[s]
        w = np.ones(len(d))
        if args.method == 'arw':
            w = arw_table(tr, t, args.cofinding, args.L)[group(d, t, args.cofinding)]
        if args.method == 'prw':
            w = prw_weights(tr, d, t)
        if args.method == 'jtt' and s == 'train':      # upweight training images the binary model gets wrong
            err = (np.load(f'{RUNS}/binary_{t}/seed_{args.seed}/train_logits.npy') >= 0) != (d[t].to_numpy() == 1)
            w = np.where(err, args.lam, 1.)
        data[s] = CXR(d, d[outputs].to_numpy(), w, group(d, t, args.cofinding))

    model, head = Backbone().cuda(), nn.Linear(1024, len(outputs)).cuda()
    opt = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=LR, weight_decay=WD)
    dl_val = DataLoader(data['val'], batch_size=128, num_workers=6)
    dro = dict(q=torch.full((4,), .25).cuda(), q_sum=torch.zeros(4).cuda(), steps=0)
    best, stale, log = float('inf'), 0, {}
    for epoch in range(EPOCHS):
        torch.manual_seed(1000*args.seed + epoch)
        dl_tr = DataLoader(data['train'], batch_size=BATCH, shuffle=True, drop_last=True, num_workers=6)
        run_epoch(model, head, dl_tr, args, opt, dro)
        val_loss, _ = run_epoch(model, head, dl_val, args, dro=dro)
        if val_loss < best:                            # early stopping on validation loss
            best, stale = val_loss, 0
            torch.save({'model': model.state_dict(), 'head': head.state_dict()}, f'{out}/best.pt')
            log = dict(best_epoch=epoch + 1, q_mean_to_best=(dro['q_sum']/max(dro['steps'], 1)).tolist())
        elif (stale := stale + 1) >= PATIENCE:
            break

    model, head = load(f'{out}/best.pt', len(outputs))
    res = {'output_names': np.array(outputs)}
    for s in ('val', 'test'):
        res[f'{s}_features'], res[f'{s}_logits'] = features(model, head, parts[s])
    np.savez(f'{out}/features.npz', **res)
    json.dump(log, open(f'{out}/train_log.json', 'w'))
    if args.method == 'binary':                        # training-split logits, used by JTT
        np.save(f'{out}/train_logits.npy', features(model, head, tr)[1][:, 0])


if __name__ == '__main__':
    main()
