# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.969 ± 0.060 | 0.94 / 0.86 | 0.94 / 0.83 |
| real+syn | feet_only | 0.945 ± 0.073 | 0.94 / 0.64 | 0.91 / 0.78 |
| real+syn | tabular_only | 0.988 ± 0.032 | 0.70 / 1.00 | 0.84 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.924 | 0.698 | 0.969 | 0.917 (50, 2) |