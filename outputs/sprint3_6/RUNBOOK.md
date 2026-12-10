# Sprint 3.6 — 90% raw-football accuracy gate

Production promotion is blocked until three independently reviewed, frozen test matches total at least 500 frames and achieve:

- precision >= 90%
- recall >= 90%
- F1 >= 0.90 pooled and >= 0.85 per match

## 1. Review v4 failures

Run:

```text
python scripts/eval_sprint3_5_ball_comparison.py \
  --candidate-weights outputs/sprint3_5/weights/best_v4.pt \
  --failure-output outputs/sprint3_6/v4_failure_review \
  --failure-confidence 0.35 \
  --device cpu
```

Review `failure_review.csv`, classify every row, and add corresponding reviewed training examples from training-only sources. Never move a validation/final-test frame into training.

## 2. Train v5 on Kaggle

Attach these Kaggle inputs before execution:

1. the existing reviewed Sprint 3.5 YOLO dataset;
2. `best_v4.pt`, renamed exactly `best_v4.pt`;
3. this repository's `scripts/kaggle_v4_mega_train.py` and `scripts/kaggle_v5_accuracy_train.py`.

Run `kaggle_v5_accuracy_train.py`. It:

- builds the same Drive + Hugging Face + verified training pool;
- preserves the 49-frame match as validation only;
- mines misses and unmatched predictions with `best_v4.pt`;
- oversamples verified hard examples;
- raises background frames toward 30% of training data;
- fine-tunes `best_v4.pt` for 40 epochs.

Download the result as `outputs/sprint3_5/weights/best_v5.pt`.

## 3. Evaluate v5

Evaluate v5 on the existing validation split first, then on each independent final-test match using the same export format as `validation_head_to_head_v4.json`.

Add every frozen test report to `configs/sprint3_6_ball_accuracy_gate.yaml` with role `final_test`.

## 4. Enforce promotion

```text
python scripts/check_ball_accuracy_gate.py \
  --config configs/sprint3_6_ball_accuracy_gate.yaml
```

A non-zero exit or `promotion_eligible: false` blocks promotion. Do not change the production default until this gate passes.
