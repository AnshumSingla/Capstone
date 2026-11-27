# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.927 ± 0.102 | 0.97 / 0.25 | 0.86 / 0.83 |
| real+syn | feet_only | 0.858 ± 0.164 | 0.95 / 0.17 | 0.83 / 0.75 |
| real+syn | tabular_only | 0.965 ± 0.050 | 0.56 / 0.97 | 0.84 / 0.97 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.803 | 0.510 | 0.969 | 0.885 (50, 2) |