| inputs | score | Brier ↓ | ECE ↓ | pooled AUC | mean prediction |
|---|---|---|---|---|---|
| feet_only | raw output | 0.138 | 0.157 | 0.949 | 0.887 |
| feet_only | threshold-shifted (predict.py) | 0.085 | 0.031 | 0.936 | 0.704 |
| feet_only | Platt, fitted per fold | 0.085 | 0.041 | 0.940 | 0.772 |
| feet_only | (true prevalence) | | | | 0.731 |
| feet+tabular | raw output | 0.074 | 0.095 | 0.982 | 0.824 |
| feet+tabular | threshold-shifted (predict.py) | 0.064 | 0.040 | 0.967 | 0.691 |
| feet+tabular | Platt, fitted per fold | 0.059 | 0.026 | 0.975 | 0.756 |
| feet+tabular | (true prevalence) | | | | 0.731 |