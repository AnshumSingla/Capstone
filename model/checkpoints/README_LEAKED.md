# DO NOT REPORT THESE NUMBERS: leaked evaluation

This folder holds the first foot model (Aug 2026, MobileNetV3-Small on Kaggle DS-001, `src/train.py`).
Its 90.0 % accuracy / AUC 0.972 (`eval_report.json`, `confusion_matrix.png`, `roc_curve.png`) came from a
**per-image** random split. DS-001 is 167 people with each foot augmented up to 6×, so 97.9 % of test images
had the same foot in training: the score measures memorisation, not generalisation (PROJECT_LOG entry 4).

Honest replacements:
- subject-level CV on real D1 feet: `../checkpoints_cv_d1/` (AUC 0.94 ± 0.07)
- final multi-site model, cross-validated: `../checkpoints_cv_multisite/` (feet AUC 0.960 [0.92–0.99]) and `../checkpoints_final/`

Kept only because the mid-semester report figures were made from it.
