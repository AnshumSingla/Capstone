# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real | feet+tabular | 0.956 ± 0.074 | 1.00 / 0.19 | 0.84 / 0.89 |
| real | feet_only | 0.941 ± 0.068 | 1.00 / 0.14 | 0.86 / 0.83 |
| real | tabular_only | 0.953 ± 0.059 | 0.88 / 0.67 | 0.77 / 1.00 |
| real+syn | feet+tabular | 0.986 ± 0.025 | 0.99 / 0.58 | 0.95 / 0.89 |
| real+syn | feet_only | 0.960 ± 0.043 | 0.99 / 0.25 | 0.91 / 0.83 |
| real+syn | tabular_only | 0.984 ± 0.042 | 0.57 / 1.00 | 0.82 / 0.94 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real | 0.989 | 0.746 | 0.579 | 0.969 | 0.646 (50, 2) |
| real+syn | 0.989 | 0.968 | 0.576 | 0.969 | 0.969 (50, 2) |