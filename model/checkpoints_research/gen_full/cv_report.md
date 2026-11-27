# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.980 ± 0.032 | 0.99 / 0.36 | 0.92 / 0.89 |
| real+syn | feet_only | 0.978 ± 0.036 | 0.99 / 0.28 | 0.89 / 0.86 |
| real+syn | tabular_only | 0.980 ± 0.053 | 0.67 / 0.97 | 0.86 / 0.97 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.954 | 0.584 | 0.969 | 0.927 (50, 2) |