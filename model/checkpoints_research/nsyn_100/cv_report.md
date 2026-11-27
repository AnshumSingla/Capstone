# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.872 ± 0.103 | 1.00 / 0.06 | 0.79 / 0.81 |
| real+syn | feet_only | 0.837 ± 0.112 | 1.00 / 0.06 | 0.79 / 0.72 |
| real+syn | tabular_only | 0.963 ± 0.046 | 0.56 / 0.94 | 0.82 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.715 | 0.535 | 0.969 | 0.667 (50, 2) |