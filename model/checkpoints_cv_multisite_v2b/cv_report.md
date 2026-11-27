# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | one_foot | 0.918 ± 0.097 | 0.95 / 0.33 | 0.88 / 0.83 |
| real+syn | tabular_only | 0.987 ± 0.032 | 0.62 / 1.00 | 0.86 / 1.00 |
| real+syn | two_feet | 0.928 ± 0.096 | 0.97 / 0.31 | 0.91 / 0.81 |
| real+syn | two_feet+tabular | 0.968 ± 0.072 | 0.98 / 0.81 | 0.95 / 0.83 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.932 | 0.688 | 0.969 | 0.875 (50, 2) |