# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.984 ± 0.025 | 0.97 / 0.58 | 0.95 / 0.89 |
| real+syn | feet_only | 0.963 ± 0.037 | 0.96 / 0.42 | 0.92 / 0.78 |
| real+syn | tabular_only | 0.982 ± 0.043 | 0.52 / 1.00 | 0.79 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.955 | 0.624 | 0.973 | 0.969 (50, 2) |