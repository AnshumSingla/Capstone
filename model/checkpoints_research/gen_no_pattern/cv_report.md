# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.991 ± 0.015 | 0.99 / 0.83 | 0.94 / 0.94 |
| real+syn | feet_only | 0.972 ± 0.035 | 0.99 / 0.44 | 0.92 / 0.86 |
| real+syn | tabular_only | 0.983 ± 0.042 | 0.58 / 1.00 | 0.83 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.948 | 0.717 | 0.969 | 0.969 (50, 2) |