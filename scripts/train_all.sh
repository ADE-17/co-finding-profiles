#!/bin/bash
# Every model in the paper (one GPU per line; lines are independent except JTT, which needs binary_Edema).
set -e
train() { python -m cofind.train "$@"; }

for s in 42 123 456 789 1024; do
  train binary --target Edema --seed $s                                      # RQ1-3
  train multilabel --seed $s                                                 # RQ1 ablation, Bayes q_y
  for L in 0 0.25 0.5 1 2.5; do
    train arw --target Edema --cofinding Cardiomegaly --L $L --seed $s       # RQ2
  done
  train prw --target Edema --seed $s                                         # RQ3
  train groupdro --target Edema --cofinding Cardiomegaly --seed $s           # RQ3
  for lam in 6 20; do train jtt --target Edema --lam $lam --seed $s; done    # RQ3
  for a in 1 10; do train cmmd --target Edema --cofinding Cardiomegaly --alpha $a --seed $s; done   # RQ3
  for L in 1 2.5; do UNCERTAIN=0 train arw --target Edema --cofinding Cardiomegaly --L $L --seed $s; done   # ablation
  UNCERTAIN=0 train binary --target Edema --seed $s
  UNCERTAIN=0 train multilabel --seed $s
  UNCERTAIN=0 train prw --target Edema --seed $s
done

for s in 42 123 456; do                                                      # other targets / co-findings
  train binary --target Atelectasis --seed $s
  train binary --target Cardiomegaly --seed $s
  for L in 1 2.5; do train arw --target Edema --cofinding Pneumonia --L $L --seed $s; done
  for L in 1 1.8; do train arw --target Edema --cofinding Pneumothorax --L $L --seed $s; done
  for c in "Pleural Effusion" "Lung Opacity" Atelectasis; do
    for L in 0.5 1.8; do train arw --target Edema --cofinding "$c" --L $L --seed $s; done
  done
  for L in 0.5 1.8; do train arw --target Atelectasis --cofinding "Pleural Effusion" --L $L --seed $s; done
done
