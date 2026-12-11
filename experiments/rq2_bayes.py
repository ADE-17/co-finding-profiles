"""RQ2: predict the effect of retraining with ARW(L) from the binary model via Bayes' rule (Eq. 7), for every ARW
run on disk (any target, any co-finding), and compare with the retrained model."""
import numpy as np
import pandas as pd
from cofind.bayes import platt_q, shift
from cofind.data import LONG, RESULTS, RUNS, SEEDS, exists, key, load_chexpert, load_logits, others, split
from cofind.metrics import cofinding_effect, standardise, summarise, youden
from cofind.weights import arw_table


def settings():
    out = []
    for d in sorted(RUNS.glob('arw_*')):
        _, target, c, L = d.name.split('_')
        out.append((target, LONG[c], float(L), d.name))
    return out


def one(df, seed):
    parts = split(df, seed)
    tr, va, te = parts['train'], parts['val'], parts['test']
    rows = []
    for target, c, L, name in settings():
        if not (exists(name, seed) and exists(f'binary_{target}', seed) and exists('multilabel', seed)):
            continue
        y, yv = te[target].to_numpy(), va[target].to_numpy()
        bv, bt = load_logits(f'binary_{target}', seed, target)
        q = platt_q(*load_logits('multilabel', seed, c), va[c].to_numpy(), yv)
        w = arw_table(tr, target, c, L)
        sv, st = bv + shift(q[1][0], q[0][0], w), bt + shift(q[1][1], q[0][1], w)
        av, at = load_logits(name, seed, target)
        cc, neg = te[c].to_numpy() == 1, y == 0
        rest = key(te, [n for n in others(target) if n != c])
        logit = lambda v: standardise(v[neg], cc[neg], rest[neg])[0]
        r = dict(seed=seed, target=target, cofinding=c, L=L,
                 logit_predicted=logit(st - bt), logit_observed=logit(at - bt),
                 q0_with_c=q[0][1][neg & cc].mean(), q0_without_c=q[0][1][neg & ~cc].mean())
        for tag, (v, t) in (('binary', (bv, bt)), ('predicted', (sv, st)), ('observed', (av, at))):
            e = cofinding_effect((t >= youden(v, yv)).astype(float), y, te, target, c)
            r |= {f'dfpr_{tag}': 100*e['fpr'], f'dtpr_{tag}': 100*e['tpr']}
        rows.append(r)
    return rows


def main():
    df = load_chexpert()
    per = pd.DataFrame([r for s in SEEDS for r in one(df, s)])
    RESULTS.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS/'rq2_bayes_per_seed.csv', index=False)
    a = summarise(per, ['target', 'cofinding', 'L'])
    a.to_csv(RESULTS/'rq2_bayes.csv', index=False)
    pd.set_option('display.width', 250)
    print(a[['target', 'cofinding', 'L', 'runs', 'logit_predicted_mean', 'logit_observed_mean', 'dfpr_binary_mean',
             'dfpr_predicted_mean', 'dfpr_observed_mean', 'dtpr_predicted_mean', 'dtpr_observed_mean']].round(2).to_string(index=False))
    for lab in ('dfpr', 'dtpr'):
        dp = a[f'{lab}_predicted_mean'] - a[f'{lab}_binary_mean']
        do = a[f'{lab}_observed_mean'] - a[f'{lab}_binary_mean']
        print(f'{lab}: settings {len(a)}, r = {np.corrcoef(dp, do)[0, 1]:.2f}, slope = {(dp*do).sum()/(dp**2).sum():.2f}, '
              f'mean |error| = {(dp - do).abs().mean():.1f} pp, zero-change baseline = {do.abs().mean():.1f} pp')
    ok = ((a.dfpr_predicted_mean - a.dfpr_observed_mean).abs() <= np.maximum(2*a.dfpr_observed_sd, 1)) & \
         ((a.dtpr_predicted_mean - a.dtpr_observed_mean).abs() <= np.maximum(2*a.dtpr_observed_sd, 1))
    print('both within 2 SD (or 1 pp):', int(ok.sum()), 'of', len(a))


if __name__ == '__main__':
    main()
