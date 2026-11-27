# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.988 ± 0.022 | 1.00 / 0.33 | 0.94 / 0.94 |
| real+syn | feet_only | 0.977 ± 0.035 | 1.00 / 0.11 | 0.94 / 0.86 |
| real+syn | tabular_only | 0.963 ± 0.058 | 0.64 / 0.92 | 0.84 / 0.97 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.904 | 0.526 | 0.969 | 0.854 (50, 2) |