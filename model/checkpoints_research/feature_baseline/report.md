| features | model | AUC (fold mean ± sd) | AUC after removing age |
|---|---|---|---|
| age_only | logreg | 0.991 ± 0.022 | 0.431 |
| thermal | gboost | 0.847 ± 0.174 | 0.448 |
| thermal | logreg | 0.872 ± 0.121 | 0.554 |
| thermal+age/bmi/sex | gboost | 0.974 ± 0.054 | 0.696 |
| thermal+age/bmi/sex | logreg | 0.997 ± 0.011 | 0.587 |
| thermal+tci | gboost | 0.847 ± 0.175 | 0.458 |
| thermal+tci | logreg | 0.868 ± 0.104 | 0.567 |