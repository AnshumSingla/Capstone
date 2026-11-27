# Cross-validated multi-site model on real D1 feet

Eval pool: 67 real subjects (18 controls) never used for generator calibration; 2x5-fold CV. Threshold picked on inner validation (Youden J).

| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |
|---|---|---|---|---|
| real+syn | feet+tabular | 0.993 ± 0.014 | 0.97 / 0.78 | 0.93 / 0.92 |
| real+syn | feet_only | 0.956 ± 0.067 | 0.98 / 0.47 | 0.87 / 0.83 |
| real+syn | tabular_only | 0.983 ± 0.042 | 0.61 / 1.00 | 0.83 / 1.00 |

## Age confound (feet image score, subject-averaged)

| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |
|---|---|---|---|---|---|
| real+syn | 0.989 | 0.938 | 0.636 | 0.969 | 0.812 (50, 2) |