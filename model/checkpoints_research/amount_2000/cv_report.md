# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.972 ± 0.055 | 0.97 / 0.72 | 0.94 / 0.92 |
| real+syn | feet_only | 0.953 ± 0.073 | 0.96 / 0.36 | 0.94 / 0.72 |
| real+syn | tabular_only | 0.980 ± 0.045 | 0.62 / 1.00 | 0.86 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.955 | 0.637 | 0.969 | 0.948 (50, 2) |