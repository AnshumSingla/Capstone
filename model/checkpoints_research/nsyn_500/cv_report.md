# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.978 ± 0.047 | 1.00 / 0.31 | 0.91 / 0.92 |
| real+syn | feet_only | 0.949 ± 0.107 | 1.00 / 0.17 | 0.91 / 0.92 |
| real+syn | tabular_only | 0.980 ± 0.042 | 0.63 / 1.00 | 0.84 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.975 | 0.474 | 0.969 | 0.979 (50, 2) |