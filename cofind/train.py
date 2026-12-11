"""Train one model and export its validation/test features and logits.

python -m cofind.train binary   --target Edema --seed 42
python -m cofind.train multilabel                --seed 42
python -m cofind.train arw      --target Edema --cofinding Cardiomegaly --L 1 --seed 42
python -m cofind.train prw      --target Edema --seed 42
python -m cofind.train groupdro --target Edema --cofinding Cardiomegaly --seed 42
python -m cofind.train jtt      --target Edema --lam 6 --seed 42          (needs the binary run)
python -m cofind.train cmmd     --target Edema --cofinding Cardiomegaly --alpha 1 --seed 42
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
from .data import CHEXPERT, LABELS, SHORT, label_group, load_chexpert, run_dir, split
from .weights import arw_weights, jtt_weights, prw_weights

EPOCHS, PATIENCE, BATCH, LR, WD = 30, 7, 32, 1e-4, 1e-5
DRO_STEP = 0.01
WORKERS = int(os.environ.get('WORKERS', 6))
TF = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class Backbone(nn.Module):
    """ImageNet DenseNet-121 -> 1024-d pooled features."""
    def __init__(self):
        super().__init__()
        self.features = torchvision.models.densenet121(weights='DEFAULT').features

    def forward(self, x):
        return nn.functional.adaptive_avg_pool2d(nn.functional.relu(self.features(x)), 1).flatten(1)


class CXR(Dataset):
    def __init__(self, d, y=None, w=None, g=None):
        n = len(d)
        self.paths = [CHEXPERT/p.replace('CheXpert-v1.0-small/', '', 1) for p in d.Path]
        self.y = torch.from_numpy(np.zeros((n, 1), np.float32) if y is None else y)
        self.w = torch.from_numpy(np.ones(n, np.float32) if w is None else w)
        self.g = torch.from_numpy(np.zeros(n, np.int64) if g is None else g)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert('RGB')), self.y[i], self.w[i], self.g[i]


def loader(ds, train):
    return DataLoader(ds, batch_size=BATCH if train else 128, shuffle=train, drop_last=train,
                      num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)


def name_of(a):
    c = SHORT.get(a.cofinding, '')
    return {'binary': f'binary_{a.target}', 'multilabel': 'multilabel', 'prw': f'prw_{a.target}',
            'arw': f'arw_{a.target}_{c}_{a.L:g}', 'groupdro': f'groupdro_{a.target}_{c}',
            'jtt': f'jtt_{a.target}_{a.lam:g}', 'cmmd': f'cmmd_{a.target}_{c}_{a.alpha:g}'}[a.method]


def mmd_penalty(f, g):
    """sum_y unbiased RBF MMD^2 between features with and without C within class y (median bandwidth)."""
    d2 = torch.cdist(f, f).pow(2)
    k = torch.exp(-d2/d2.detach().median().clamp(min=1e-6))
    within = lambda m: (k[m][:, m].sum() - m.sum())/(m.sum()*(m.sum() - 1))
    tot = f.new_zeros(())
    for y in (0, 1):
        a, b = g == 2*y + 1, g == 2*y
        if a.sum() >= 2 and b.sum() >= 2:
            tot = tot + within(a) + within(b) - 2*k[a][:, b].mean()
    return tot


def epoch(model, head, dl, dtype, opt=None, scaler=None, dro=None, alpha=None):
    """One pass. Returns the (weighted / worst-group) loss and, without opt, the logits."""
    train = opt is not None
    model.train(train)
    head.train(train)
    bce = nn.BCEWithLogitsLoss(reduction='none')
    tot, n, outs = 0., 0, []
    gsum, gcnt = torch.zeros(4, device='cuda'), torch.zeros(4, device='cuda')
    with torch.set_grad_enabled(train):
        for x, y, w, g in dl:
            x, y, w, g = x.cuda(non_blocking=True).to(memory_format=torch.channels_last), y.cuda(), w.cuda(), g.cuda()
            with torch.autocast('cuda', dtype=dtype):
                f = model(x)
                z = head(f).float()
            per = bce(z, y).mean(1)
            if dro is None:
                loss = (per*w).mean()
                if alpha and train:
                    loss = loss + alpha*mmd_penalty(f.float(), g)
            else:
                onehot = nn.functional.one_hot(g, 4).float()
                gl = (onehot.T @ per)/onehot.sum(0).clamp(min=1)
                gsum, gcnt = gsum + (onehot.T @ per).detach(), gcnt + onehot.sum(0)
                if train:
                    dro['q'] = dro['q']*torch.exp(DRO_STEP*gl.detach())
                    dro['q'] = dro['q']/dro['q'].sum()
                    dro['q_sum'], dro['steps'] = dro['q_sum'] + dro['q'], dro['steps'] + 1
                loss = (dro['q']*gl).sum()
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                outs.append(z.cpu())
            tot, n = tot + loss.item()*len(x), n + len(x)
    if dro is not None and not train:
        tot, n = (gsum/gcnt.clamp(min=1)).max().item(), 1
    return tot/n, (torch.cat(outs).numpy() if outs else None)


@torch.inference_mode()
def forward_all(model, head, d, dtype=torch.float32):
    model.eval()
    head.eval()
    feats, logits = [], []
    for x, _, _, _ in loader(CXR(d), False):
        with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
            f = model(x.cuda(non_blocking=True).to(memory_format=torch.channels_last)).float()
        feats.append(f.half().cpu())
        logits.append(head(f).float().cpu())
    return torch.cat(feats).numpy(), torch.cat(logits).numpy()


def load(path, n_out):
    ck = torch.load(path, map_location='cuda', weights_only=False)
    model, head = Backbone().cuda().to(memory_format=torch.channels_last), nn.Linear(1024, n_out).cuda()
    model.load_state_dict(ck['model'])
    head.load_state_dict(ck['head'])
    return model, head


def binary_train_logits(target, seed, train_df, dtype):
    """Logits of the binary model on its own training split (JTT error set)."""
    path = run_dir(f'binary_{target}', seed)/'train_logits.npy'
    if not path.exists():
        model, head = load(run_dir(f'binary_{target}', seed)/'best.pt', 1)
        np.save(path, forward_all(model, head, train_df, dtype)[1][:, 0])
    return np.load(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('method', choices=['binary', 'multilabel', 'arw', 'prw', 'groupdro', 'jtt', 'cmmd'])
    p.add_argument('--target', default='Edema')
    p.add_argument('--cofinding', default='Cardiomegaly')
    p.add_argument('--L', type=float, default=1.)
    p.add_argument('--lam', type=float, default=6.)
    p.add_argument('--alpha', type=float, default=1.)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    out = run_dir(name_of(a), a.seed)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'features.npz').exists():
        return print('done', out)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    parts = split(load_chexpert(), a.seed)
    tr = parts['train']
    names = LABELS if a.method == 'multilabel' else [a.target]

    data = {}
    for s in ('train', 'val'):
        d = parts[s]
        w, g = None, None
        if a.method == 'arw':
            w = arw_weights(tr, d, a.target, a.cofinding, a.L)
        elif a.method == 'prw':
            w = prw_weights(tr, d, a.target)
        elif a.method == 'jtt' and s == 'train':
            w = jtt_weights(binary_train_logits(a.target, a.seed, tr, dtype), d[a.target].to_numpy(), a.lam)
        if a.method in ('groupdro', 'cmmd'):
            g = label_group(d, a.target, a.cofinding)
        data[s] = CXR(d, d[names].to_numpy().astype(np.float32), w, g)

    model, head = Backbone().cuda().to(memory_format=torch.channels_last), nn.Linear(1024, len(names)).cuda()
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    st = dict(epoch=0, best=float('inf'), stale=0, q=[.25]*4, q_sum=[0.]*4, steps=0, q_best=None, log=[])
    if (out/'last.pt').exists():
        ck = torch.load(out/'last.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model'])
        head.load_state_dict(ck['head'])
        opt.load_state_dict(ck['opt'])
        st = ck['state']
    dl_tr, dl_va = loader(data['train'], True), loader(data['val'], False)
    alpha = a.alpha if a.method == 'cmmd' else None

    while st['epoch'] < EPOCHS and st['stale'] < PATIENCE:
        torch.manual_seed(a.seed*1000 + st['epoch'])
        dro = None
        if a.method == 'groupdro':
            dro = dict(q=torch.tensor(st['q'], device='cuda'), q_sum=torch.tensor(st['q_sum'], device='cuda'), steps=st['steps'])
        tr_loss, _ = epoch(model, head, dl_tr, dtype, opt, scaler, dro, alpha)
        va_loss, _ = epoch(model, head, dl_va, dtype, dro=dro)
        st['epoch'] += 1
        if dro is not None:
            st['q'], st['q_sum'], st['steps'] = dro['q'].tolist(), dro['q_sum'].tolist(), dro['steps']
        st['log'].append(dict(epoch=st['epoch'], train_loss=tr_loss, val_loss=va_loss))
        print(json.dumps(st['log'][-1]), flush=True)
        if va_loss < st['best']:
            st['best'], st['stale'] = va_loss, 0
            if dro is not None:
                st['q_best'] = [v/st['steps'] for v in st['q_sum']]   # time-averaged group weights up to this epoch
            torch.save({'model': model.state_dict(), 'head': head.state_dict(), 'epoch': st['epoch']}, out/'best.pt')
        else:
            st['stale'] += 1
        torch.save({'model': model.state_dict(), 'head': head.state_dict(), 'opt': opt.state_dict(), 'state': st}, out/'last.pt')

    model, head = load(out/'best.pt', len(names))
    res = {'output_names': np.array(names)}
    for s in ('val', 'test'):
        res[f'{s}_features'], res[f'{s}_logits'] = forward_all(model, head, parts[s])
        res[f'{s}_image_paths'] = parts[s].Path.to_numpy(str)
    np.savez(out/'features.npz', **res)
    (out/'train_log.json').write_text(json.dumps(dict(args=vars(a), log=st['log'], q_mean_to_best=st['q_best']), indent=1))


if __name__ == '__main__':
    main()
