# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.973 ± 0.033 | 0.99 / 0.33 | 0.93 / 0.92 |
| real+syn | feet_only | 0.958 ± 0.060 | 0.99 / 0.17 | 0.92 / 0.89 |
| real+syn | tabular_only | 0.967 ± 0.057 | 0.66 / 1.00 | 0.84 / 0.97 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.895 | 0.575 | 0.969 | 0.906 (50, 2) |