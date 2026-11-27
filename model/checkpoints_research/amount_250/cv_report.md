# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.982 ± 0.043 | 1.00 / 0.11 | 0.90 / 0.97 |
| real+syn | feet_only | 0.976 ± 0.045 | 1.00 / 0.06 | 0.88 / 0.94 |
| real+syn | tabular_only | 0.977 ± 0.034 | 0.65 / 0.94 | 0.86 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.913 | 0.455 | 0.969 | 0.958 (50, 2) |