# Multi-site model report

## Real test subjects (D1 feet; only feet exist for real subjects)

| inputs | n | AUC | accuracy |
|---|---|---|---|
| feet_only | 34 | 0.978 | 0.735 |
| tabular_only | 34 | 0.987 | 0.794 |
| feet+tabular | 34 | 1.000 | 0.912 |

Tabular includes real D1 age; D1 controls are ~28 y younger, so tabular-only mostly measures age.

## Synthetic holdout: robustness to missing photos (NOT diagnostic accuracy)

| sites given | AUC | glucose MAE (mg/dL) |
|---|---|---|
| feet | 0.986 | 26.0 |
| feet +tab | 0.991 | 24.7 |
| hands | 0.653 | 31.9 |
| hands +tab | 0.781 | 28.2 |
| face | 0.555 | 33.4 |
| face +tab | 0.733 | 29.6 |
| tongue | 0.657 | 31.7 |
| tongue +tab | 0.755 | 28.0 |
| feet+hands | 0.986 | 25.7 |
| feet+hands +tab | 0.990 | 24.5 |
| feet+face | 0.986 | 25.9 |
| feet+face +tab | 0.990 | 24.6 |
| feet+tongue | 0.987 | 25.9 |
| feet+tongue +tab | 0.991 | 24.5 |
| hands+face | 0.642 | 32.6 |
| hands+face +tab | 0.760 | 28.8 |
| hands+tongue | 0.727 | 31.6 |
| hands+tongue +tab | 0.776 | 27.8 |
| face+tongue | 0.625 | 32.3 |
| face+tongue +tab | 0.752 | 28.5 |
| feet+hands+face | 0.986 | 25.7 |
| feet+hands+face +tab | 0.990 | 24.4 |
| feet+hands+tongue | 0.987 | 25.6 |
| feet+hands+tongue +tab | 0.991 | 24.3 |
| feet+face+tongue | 0.986 | 25.8 |
| feet+face+tongue +tab | 0.991 | 24.4 |
| hands+face+tongue | 0.689 | 32.0 |
| hands+face+tongue +tab | 0.764 | 28.1 |
| feet+hands+face+tongue | 0.987 | 25.6 |
| feet+hands+face+tongue +tab | 0.991 | 24.2 |
| tabular_only | 0.743 | 29.2 |