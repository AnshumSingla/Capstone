# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.973 ± 0.055 | 1.00 / 0.39 | 0.88 / 0.97 |
| real+syn | feet_only | 0.968 ± 0.054 | 1.00 / 0.17 | 0.89 / 0.94 |
| real+syn | tabular_only | 0.973 ± 0.049 | 0.67 / 0.97 | 0.84 / 0.97 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.898 | 0.437 | 0.969 | 0.823 (50, 2) |