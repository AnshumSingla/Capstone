# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.986 ± 0.019 | 1.00 / 0.64 | 0.91 / 0.86 |
| real+syn | feet_only | 0.956 ± 0.037 | 1.00 / 0.33 | 0.92 / 0.81 |
| real+syn | tabular_only | 0.983 ± 0.042 | 0.61 / 1.00 | 0.84 / 0.94 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.966 | 0.588 | 0.969 | 0.938 (50, 2) |