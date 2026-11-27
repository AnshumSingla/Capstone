# Multi-site model report

## Real test subjects (D1 feet; only feet exist for real subjects)

| inputs | n | AUC | accuracy |
|---|---|---|---|
| feet_only | 34 | 0.956 | 0.794 |
| tabular_only | 34 | 0.991 | 0.735 |
| feet+tabular | 34 | 0.982 | 0.912 |

Tabular includes real D1 age; D1 controls are ~28 y younger, so tabular-only mostly measures age.

## Synthetic holdout: robustness to missing photos (NOT diagnostic accuracy)

| sites given | AUC | glucose MAE (mg/dL) |
|---|---|---|
| feet | 0.985 | 28.7 |
| feet +tab | 0.991 | 27.3 |
| hands | 0.688 | 31.3 |
| hands +tab | 0.777 | 27.6 |
| face | 0.600 | 32.8 |
| face +tab | 0.755 | 28.6 |
| tongue | 0.403 | 32.1 |
| tongue +tab | 0.738 | 28.1 |
| feet+hands | 0.985 | 28.3 |
| feet+hands +tab | 0.991 | 26.9 |
| feet+face | 0.985 | 28.5 |
| feet+face +tab | 0.991 | 27.1 |
| feet+tongue | 0.984 | 28.5 |
| feet+tongue +tab | 0.991 | 27.1 |
| hands+face | 0.697 | 31.9 |
| hands+face +tab | 0.773 | 27.9 |
| hands+tongue | 0.678 | 31.4 |
| hands+tongue +tab | 0.765 | 27.6 |
| face+tongue | 0.570 | 32.2 |
| face+tongue +tab | 0.750 | 28.1 |
| feet+hands+face | 0.985 | 28.1 |
| feet+hands+face +tab | 0.991 | 26.8 |
| feet+hands+tongue | 0.985 | 28.2 |
| feet+hands+tongue +tab | 0.991 | 26.8 |
| feet+face+tongue | 0.984 | 28.3 |
| feet+face+tongue +tab | 0.991 | 26.9 |
| hands+face+tongue | 0.687 | 31.6 |
| hands+face+tongue +tab | 0.765 | 27.7 |
| feet+hands+face+tongue | 0.985 | 28.0 |
| feet+hands+face+tongue +tab | 0.991 | 26.6 |
| tabular_only | 0.743 | 28.9 |