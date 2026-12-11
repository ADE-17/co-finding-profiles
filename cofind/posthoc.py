import numpy as np
from sklearn.linear_model import LogisticRegression
from .data import label_group

C_REG = 0.1


def leace(x, z, eps=1e-6):
    """LEACE (Belrose et al. 2023): least-squares linear erasure of z from x."""
    mu = x.mean(0)
    xc, zc = x - mu, z - z.mean(0)
    sxx, sxz = xc.T @ xc/len(x), xc.T @ zc/len(x)
    val, vec = np.linalg.eigh(sxx)
    val = np.clip(val, eps*val.max(), None)
    w, w_inv = (vec/np.sqrt(val)) @ vec.T, (vec*np.sqrt(val)) @ vec.T
    q, r = np.linalg.qr(w @ sxz)
    q = q[:, np.abs(np.diag(r)) > 1e-8*np.abs(r).max()]
    proj = w_inv @ q @ q.T @ w
    return lambda f: f - (f - mu) @ proj.T


def val_halves(va, seed):
    """Patient-disjoint halves of the validation split: A (fit) and B (threshold)."""
    pids = va.patient_id.unique()
    return va.patient_id.isin(np.random.default_rng(seed).permutation(pids)[:len(pids)//2]).to_numpy()


def standardised_features(fv, ft, a):
    mu, sd = fv[a].mean(0), fv[a].std(0) + 1e-6
    return (fv - mu)/sd, (ft - mu)/sd


def dfr(fv, ft, va, target, c, a, seed, balanced=True, reps=10):
    """Logistic head on frozen features of half A, averaged over group-balanced subsamples."""
    y, g = va[target].to_numpy(), label_group(va, target, c)
    idx = np.where(a)[0]
    rng = np.random.default_rng(seed)
    coef, icpt = [], []
    for _ in range(reps if balanced else 1):
        if balanced:
            n = min(np.sum(g[idx] == k) for k in range(4))
            sel = np.concatenate([rng.choice(idx[g[idx] == k], n, replace=False) for k in range(4)])
        else:
            sel = idx
        m = LogisticRegression(C=C_REG, max_iter=2000).fit(fv[sel], y[sel])
        coef.append(m.coef_[0])
        icpt.append(m.intercept_[0])
    w, b = np.mean(coef, 0), np.mean(icpt)
    return fv @ w + b, ft @ w + b


def leace_refit(fv, ft, va, target, c, a):
    """Erase C from the frozen features (fit on half A), refit the head on half A."""
    erase = leace(fv[a].astype(np.float64), va[c].to_numpy()[a, None].astype(np.float64))
    fv, ft = erase(fv.astype(np.float64)), erase(ft.astype(np.float64))
    m = LogisticRegression(C=C_REG, max_iter=2000).fit(fv[a], va[target].to_numpy()[a])
    return m.decision_function(fv), m.decision_function(ft)
