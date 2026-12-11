# Rethinking Shortcut Learning Through Co-occurring Findings

Code for the paper. Target: edema on CheXpert; co-finding: cardiomegaly (CM). External test set: NIH ChestX-ray14.
Splits, seeds, hyperparameters and run counts are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```
cofind/
  data.py      labels, patient-disjoint split, co-finding profiles
  weights.py   ARW, PRW, JTT weights; effective association L_m
  train.py     all training methods (binary, multi-label, ARW, PRW, GroupDRO, JTT, conditional MMD)
  metrics.py   Youden threshold, co-finding effect (Eq. 2), profile variation, simulated shift
  posthoc.py   DFR and LEACE on frozen features
  bayes.py     Bayes prediction of the ARW effect (Eq. 7)
experiments/
  rq1_profiles.py          RQ1: per-profile rates, co-finding effects for 3 targets, CM linear probe
  rq2_association.py       RQ2: ARW(L) models, CM / pneumonia effects, simulated shift
  rq2_bayes.py             RQ2: predicted vs observed effect of reweighting (17 settings)
  rq3_methods.py           RQ3: prior-driven and remaining parts for each mitigation method
  ablation_first_study.py  ablation: first study per patient
  ablation_nih.py          ablation: transfer to NIH ChestX-ray14
scripts/train_all.sh       every training run of the paper
```

## Setup

```bash
pip install -r requirements.txt
export CHEXPERT_DIR=/path/to/CheXpert-v1.0-small   # contains train.csv and train/
export NIH_DIR=/path/to/nih                         # contains Data_Entry_2017.csv and the PNG images
export RUNS_DIR=runs RESULTS_DIR=results
```

## Reproduce

```bash
bash scripts/train_all.sh                    # train all models (GPU)

python -m experiments.rq1_profiles          # per-profile table, co-finding effects
python -m experiments.rq2_association       # association table, removed-prior figure, simulated shift
python -m experiments.rq2_bayes             # prediction figure
python -m experiments.rq3_methods           # mitigation-methods table

UNCERTAIN=0 python -m experiments.rq2_association   # ablation: uncertain labels as negative
UNCERTAIN=0 python -m experiments.rq2_bayes
python -m experiments.ablation_first_study
python -m experiments.ablation_nih subset
for r in binary_Edema arw_Edema_CM_1 arw_Edema_CM_2.5 prw_Edema; do
  for s in 42 123 456 789 1024; do python -m experiments.ablation_nih score $r $s; done
done
python -m experiments.ablation_nih evaluate
```

Each script writes `<name>_per_seed.csv` (one row per run) and `<name>.csv` (mean and SD over runs) to `RESULTS_DIR`.

## Pseudocode

**Co-finding effect (Eq. 2).** Compare images with C to images with the same other findings without C.
```
input: decisions ŷ, labels y, co-finding C, other findings K' (all findings except target and C)
for class y in {1 (TPR), 0 (FPR)}:
    for each stratum k of K' with >= 20 images with C and >= 20 without C:
        d_k = mean(ŷ | y, K'=k, C=1) - mean(ŷ | y, K'=k, C=0)
        n_k = #images with C in stratum k
    Δ_C r_y = Σ_k n_k d_k / Σ_k n_k
```

**Association reweighting, ARW(L).**
```
L = P(Y=1 | C=1) / P(Y=1)                                  # 1.67 for edema and CM
target joint P_L keeps P(Y=1)=p_y and P(C=1)=p_c:
    P_L(C=1 | Y=1) = L p_c
    P_L(C=1 | Y=0) = (p_c - L p_y p_c) / (1 - p_y)
w_L(y, c) = P_L(c | y) / P(c | y)                          # = P_L(y, c) / P(y, c)
train with loss  mean_i  w_L(y_i, c_i) · BCE(f(x_i), y_i)   # uniform mini-batches, no image removed
```

**Profile reweighting, PRW.**
```
group g(x) = exact co-finding profile k   if train has >= 50 images of each class with k
           = coarse profile (heart / pleural / lung / other present)   if that has >= 50 of each class
           = 'rare'                                                     otherwise
w(y, g) = P(Y=y) / P(Y=y | g),   normalised to mean 1 on the training split
```

**Bayes prediction of ARW (Eq. 7).**
```
q_y(x) = Platt(multi-label C logit), fitted on validation images of class y   (y = 0, 1)
Δ_L(x) = log[(q_1 w_L(1,1) + (1-q_1) w_L(1,0)) / (q_0 w_L(0,1) + (1-q_0) w_L(0,0))]
predicted model: binary logit + Δ_L(x) on validation and test; Youden threshold on shifted validation logits
compare its Δ_C TPR / FPR with the model retrained with ARW(L)
```

**RQ3 decomposition.**
```
ARW curve: (L, Δ_CM FPR) for L in {0, 0.25, 0.5, 1, 2.5} and the binary model at L = 1.67 (same seed)
L_m: association of the method's effective training weights
    GroupDRO   time-averaged group weights / group training share
    JTT        mean image weight per (y, c) group
    DFR        1 (group-balanced refit)
    LEACE      association of the validation half used for the refit
    cond. MMD  1.67 (label weights unchanged)
    PRW        association under the PRW weights
expected     = interp(ARW curve, L_m)
prior-driven = Δ_CM FPR(binary) - expected
remaining    = expected - Δ_CM FPR(method)
```

**Mitigation methods.**
```
GroupDRO   groups 2y + c; q ← q · exp(0.01 · group loss), normalised, every step; loss = Σ_g q_g loss_g;
           early stopping on the worst-group validation loss
JTT        error set = training images misclassified by the binary model (logit >= 0 vs label);
           weight λ on the error set, 1 elsewhere; λ ∈ {6, 20}
cond. MMD  BCE + α Σ_y MMD²(features | y, C=1 ; features | y, C=0), RBF kernel, median bandwidth per batch; α ∈ {1, 10}
DFR        frozen binary-model features; logistic regression (C = 0.1) on validation half A,
           10 group-balanced subsamples, coefficients averaged; threshold on half B
LEACE      erase CM linearly from the frozen features (fit on half A), refit the head on half A; threshold on half B
λ and α: highest worst-group accuracy on the validation split
```
