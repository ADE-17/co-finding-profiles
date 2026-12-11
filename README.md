# Rethinking Shortcut Learning Through Co-occurring Findings

Target: edema on CheXpert; co-finding: cardiomegaly (CM); external test set: NIH ChestX-ray14.

| file | content |
|---|---|
| `common.py` | labels, patient-disjoint split, ARW and PRW weights, co-finding effect (Eq. 2) |
| `train.py` | training: binary, multi-label, ARW, PRW, GroupDRO, JTT, conditional MMD |
| `rq1.py` | per-profile evaluation; co-finding effects for edema, CM and atelectasis |
| `rq2.py` | ARW models (association removed / original / strengthened / reversed); Bayes prediction (Eq. 7); simulated shift |
| `rq3.py` | mitigation methods (GroupDRO, JTT, DFR, conditional MMD, LEACE, PRW): prior-driven and remaining parts |
| `ablations.py` | first study per patient; transfer to NIH ChestX-ray14 |

Requirements: Python 3.11, PyTorch 2.5.1, torchvision 0.20.1, scikit-learn 1.9.1, NumPy, pandas, Pillow.
Data paths are set at the top of `common.py` (CheXpert) and `ablations.py` (NIH, images in one folder).

## Data and splits

- CheXpert-v1.0-small, `train.csv`: 223,413 images of 64,539 patients (images with unknown sex removed).
- Labels: blank → 0, uncertain → 1 (ablation: uncertain → 0). Co-findings: the 11 other findings (excluding No Finding and Support Devices).
- Patient-disjoint split, 70 / 15 / 15 (train / validation / test); patients are permuted with `numpy.random.RandomState(seed)`, so each seed has its own split.

| split | images (mean over seeds) | patients | edema | CM | edema–CM association L |
|---|---|---|---|---|---|
| train | 156,356 | 45,177 | 29.2% | 15.7% | 1.67 |
| validation | 33,744 | 9,680 | 29.2% | 15.8% | 1.65 |
| test | 33,313 | 9,682 | 29.2% | 15.7% | 1.68 |

- Validation: early stopping, Youden threshold, Platt calibration (Eq. 7), hyperparameter choice (JTT, cond. MMD), and DFR / LEACE heads (fit on one patient-disjoint half, threshold on the other).
- Test: reporting only.
- NIH: every image with edema, CM or pneumonia plus 12,000 random other images (seed 0), reweighted by 1 / sampling probability.

## Seeds

| models | seeds |
|---|---|
| edema: binary, multi-label, ARW with CM (L = 0, 0.25, 0.5, 1, 2.5), PRW, GroupDRO, JTT, cond. MMD | 42, 123, 456, 789, 1024 |
| ablation, uncertain → 0: binary, multi-label, ARW with CM (L = 1, 2.5), PRW | 42, 123, 456, 789, 1024 |
| binary CM and atelectasis models; ARW with pneumonia (L = 1, 2.5), PTX (1, 1.8), PE, LO, atelectasis (0.5, 1.8); atelectasis–PE (0.5, 1.8) | 42, 123, 456 |

The seed fixes the split, the initialisation of the head, and the shuffling (`torch.manual_seed(1000·seed + epoch)`).
Results are mean ± SD over runs.

## Training

- ImageNet DenseNet-121, 256 × 256 images, no augmentation.
- Adam, learning rate 1e-4, weight decay 1e-5, batch size 32, at most 30 epochs, early stopping on validation loss (patience 7). Mixed precision (bf16).
- Binary: one output. Multi-label: all 14 CheXpert labels.
- ARW(L): loss weight w_L(y, c) = P_L(y, c) / P(y, c), keeping P(Y=1) and P(C=1).
- PRW: w(y, k) = P(Y=y) / P(Y=y | k) over profiles with ≥ 50 training images per class (others pooled into coarse groups).
- GroupDRO: 4 groups (edema × CM), step size 0.01, early stopping on worst-group validation loss.
- JTT: weight λ ∈ {6, 20} on training images the binary model misclassifies.
- Conditional MMD: weight α ∈ {1, 10}, RBF kernel with median bandwidth.
- DFR / LEACE: logistic regression (C = 0.1) on the frozen binary-model features; DFR averages 10 group-balanced subsamples.

```
python train.py binary --target Edema --seed 42
python train.py arw --target Edema --cofinding Cardiomegaly --L 1 --seed 42
python rq1.py; python rq2.py; python rq3.py; python ablations.py
```
