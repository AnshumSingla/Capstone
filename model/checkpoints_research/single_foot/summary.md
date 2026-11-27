| mode | features | classifier | AUC (fold mean ± sd) | AUC beyond age |
|---|---|---|---|---|
| one_foot | mnv3_imnet | logreg | 0.947 ± 0.052 | 0.632 |
| one_foot | dinov2_s | logreg | 0.946 ± 0.062 | 0.531 |
| one_foot | handcrafted | logreg | 0.929 ± 0.058 | 0.569 |
| one_foot | handcrafted | adaboost | 0.917 ± 0.059 | 0.590 |
| one_foot | handcrafted | gboost | 0.911 ± 0.063 | 0.520 |
| two_feet | dinov2_s | logreg | 0.961 ± 0.059 | 0.644 |
| two_feet | handcrafted | logreg | 0.961 ± 0.066 | 0.696 |
| two_feet | mnv3_imnet | logreg | 0.954 ± 0.063 | 0.672 |
| two_feet | handcrafted | gboost | 0.952 ± 0.074 | 0.582 |
| two_feet | handcrafted | adaboost | 0.944 ± 0.066 | 0.617 |