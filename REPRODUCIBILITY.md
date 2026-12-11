# Reproducibility

## Data

| | |
|---|---|
| Training / evaluation | CheXpert-v1.0-small, `train.csv` (223,413 images, 64,539 patients after dropping images with unknown sex) |
| External test | NIH ChestX-ray14 subset: every image with edema, CM or pneumonia, plus 12,000 random other images (seed 0); population rates use weights 1 / p_sample |
| Labels | 14 CheXpert labels; blank → 0; uncertain (−1) → 1 (main) or → 0 (ablation, `UNCERTAIN=0`) |
| Co-findings | the 11 other findings (all labels except the target, No Finding and Support Devices) |
| Images | resized to 256 × 256, RGB, ImageNet normalisation, no augmentation |

## Splits

Patient-disjoint 70 / 15 / 15 (train / validation / test), one split per seed (`cofind/data.py: split`):

```
patients = unique patient ids in train.csv order (first appearance)
order    = numpy.random.RandomState(seed).permutation(patients)
train    = order[: int(0.70 n)]
val      = order[int(0.70 n) : int(0.70 n) + int(0.15 n)]
test     = the rest
```

| split | images (mean over seeds) | patients | edema | CM | edema–CM association L |
|---|---|---|---|---|---|
| train | 156,356 | 45,177 | 29.2% | 15.7% | 1.67 |
| val | 33,744 | 9,680 | 29.2% | 15.8% | 1.65 |
| test | 33,313 | 9,682 | 29.2% | 15.7% | 1.68 |

The validation split is used for early stopping, thresholds, Platt calibration (Bayes) and the DFR / LEACE refits
(split into two patient-disjoint halves with `numpy.random.default_rng(seed)`). The test split is used only for reporting.

## Seeds

| | seeds | runs |
|---|---|---|
| Edema / CM models (binary, multi-label, ARW, PRW, GroupDRO, JTT, cond. MMD) | 42, 123, 456, 789, 1024 | 5 |
| Ablation: uncertain labels as negative (binary, multi-label, ARW, PRW) | 42, 123, 456, 789, 1024 | 5 |
| Other targets (atelectasis, CM) and other co-findings (pneumonia, PE, LO, atelectasis, PTX) | 42, 123, 456 | 3 |

The seed sets the split, the weight initialisation of the head (`torch.manual_seed(seed)`), and the shuffling
(`torch.manual_seed(1000·seed + epoch)` at every epoch). Results are mean ± SD over runs.

## Training

| | |
|---|---|
| Backbone | DenseNet-121, ImageNet weights (torchvision `DEFAULT`), 1024-d pooled features + linear head |
| Loss | binary cross-entropy (per-image weights for ARW, PRW, JTT) |
| Optimiser | Adam, learning rate 1e-4, weight decay 1e-5 |
| Batch | 32 (train, shuffled, last batch dropped), 128 (evaluation) |
| Epochs | at most 30, early stopping on validation loss, patience 7, best checkpoint kept |
| Precision | bf16 autocast where supported, otherwise fp16 with loss scaling |
| Binary / multi-label | one output (target) / 14 outputs (all CheXpert labels) |
| ARW | L ∈ {0, 0.25, 0.5, 1, 2.5} for CM; {1, 2.5} for pneumonia; {1, 1.8} for PTX; {0.5, 1.8} for PE, LO, atelectasis |
| PRW | exact profiles need ≥ 50 training images per class, else coarse groups, else 'rare' |
| GroupDRO | 4 groups (edema × CM), step size 0.01, early stopping on worst-group validation loss |
| JTT | λ ∈ {6, 20} |
| Conditional MMD | α ∈ {1, 10} |
| DFR / LEACE | logistic regression, C = 0.1, on standardised frozen binary-model features; DFR averages 10 group-balanced subsamples |

About 11 minutes per epoch on one GPU with 11–24 GB memory. 132 models in total (`scripts/train_all.sh`).

## Evaluation

| | |
|---|---|
| Threshold | Youden's J on the model's own validation logits (DFR / LEACE: validation half B; NIH: weighted Youden on NIH) |
| Co-finding effect (Eq. 2) | strata = exact set of the other findings; ≥ 20 images with and without C per stratum; weighted by count with C |
| Within-profile AUROC | shown when the profile has ≥ 30 images of each class |
| Profile variation | Σ_k P(k) \|r_k − r\| over PRW groups, minus the mean over 20 shuffles of the decisions |
| Bayes q_y(x) | Platt scaling (logistic regression on the multi-label CM logit), fitted separately on edema-positive and edema-negative validation images |
| Simulated shift | edema-negative test images reweighted by 0.5 + 0.5 · 1{heart finding} / P(heart finding), within each sex: the heart-related share rises from 21% to 60% |
| First study | all views of each test patient's lowest study number |

## Model outputs

`runs/<name>/seed_<seed>/features.npz` holds validation and test penultimate features (fp16), logits, output names and
image paths; `train_log.json` holds the loss curve (and GroupDRO's time-averaged group weights).
Run names: `binary_<target>`, `multilabel`, `arw_<target>_<C>_<L>`, `prw_<target>`, `groupdro_Edema_CM`,
`jtt_Edema_<λ>`, `cmmd_Edema_CM_<α>`.

## Software

Python 3.11, PyTorch 2.5.1 (CUDA 12.4), torchvision 0.20.1, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.0.6 (`requirements.txt`).
