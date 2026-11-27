# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | one_foot | 0.870 ± 0.136 | 0.99 / 0.17 | 0.82 / 0.67 |
| real+syn | tabular_only | 0.973 ± 0.049 | 0.63 / 1.00 | 0.85 / 0.97 |
| real+syn | two_feet | 0.902 ± 0.090 | 0.99 / 0.17 | 0.84 / 0.64 |
| real+syn | two_feet+tabular | 0.960 ± 0.063 | 1.00 / 0.50 | 0.89 / 0.86 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.851 | 0.511 | 0.969 | 0.792 (50, 2) |