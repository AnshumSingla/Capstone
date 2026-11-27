# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.969 ± 0.039 | 0.99 / 0.28 | 0.85 / 0.94 |
| real+syn | feet_only | 0.948 ± 0.080 | 0.99 / 0.19 | 0.86 / 0.86 |
| real+syn | tabular_only | 0.957 ± 0.085 | 0.65 / 0.94 | 0.87 / 0.94 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.849 | 0.543 | 0.969 | 0.875 (50, 2) |