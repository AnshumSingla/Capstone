| data | site | perturbation | AUC v1 | AUC v2 | flips v1 | flips v2 |
|---|---|---|---|---|---|---|
| real D1 | feet | clean | 0.933 | 0.862 | 0% | 0% |
| real D1 | feet | emissivity 0.96 | 0.938 | 0.867 | 3% | 0% |
| real D1 | feet | room +4 °C | 0.889 | 0.791 | 9% | 9% |
| real D1 | feet | offset +1 °C | 0.902 | 0.836 | 6% | 6% |
| real D1 | feet | noise 0.1 °C | 0.840 | 0.876 | 21% | 3% |
| real D1 | feet | noise 0.2 °C | 0.804 | 0.871 | 21% | 6% |
| real D1 | feet | scale ×0.9 | 0.898 | 0.893 | 12% | 6% |
| real D1 | feet | scale ×1.1 | 0.902 | 0.893 | 21% | 0% |
| real D1 | feet | rotate 5° | 0.911 | 0.880 | 21% | 6% |
| real D1 | feet | rotate 15° | 0.893 | 0.902 | 12% | 6% |
| synthetic | feet | clean | 0.994 | 0.636 | 0% | 0% |
| synthetic | feet | emissivity 0.96 | 0.994 | 0.634 | 0% | 2% |
| synthetic | feet | room +4 °C | 0.993 | 0.589 | 4% | 8% |
| synthetic | feet | offset +1 °C | 0.992 | 0.592 | 4% | 6% |
| synthetic | feet | noise 0.1 °C | 0.974 | 0.647 | 6% | 3% |
| synthetic | feet | noise 0.2 °C | 0.920 | 0.613 | 14% | 5% |
| synthetic | feet | scale ×0.9 | 0.997 | 0.616 | 6% | 2% |
| synthetic | feet | scale ×1.1 | 0.993 | 0.619 | 4% | 2% |
| synthetic | feet | rotate 5° | 0.988 | 0.618 | 2% | 3% |
| synthetic | feet | rotate 15° | 0.976 | 0.558 | 5% | 4% |
| synthetic | hands | clean | 0.650 | 0.807 | 0% | 0% |
| synthetic | hands | emissivity 0.96 | 0.650 | 0.803 | 2% | 3% |
| synthetic | hands | room +4 °C | 0.630 | 0.834 | 4% | 16% |
| synthetic | hands | offset +1 °C | 0.633 | 0.832 | 2% | 14% |
| synthetic | hands | noise 0.1 °C | 0.634 | 0.795 | 2% | 5% |
| synthetic | hands | noise 0.2 °C | 0.629 | 0.790 | 3% | 12% |
| synthetic | hands | scale ×0.9 | 0.636 | 0.777 | 6% | 17% |
| synthetic | hands | scale ×1.1 | 0.650 | 0.793 | 10% | 11% |
| synthetic | hands | rotate 5° | 0.642 | 0.794 | 12% | 10% |
| synthetic | hands | rotate 15° | 0.635 | 0.785 | 8% | 14% |
| synthetic | face | clean | 0.578 | 0.630 | 0% | 0% |
| synthetic | face | emissivity 0.96 | 0.584 | 0.625 | 0% | 6% |
| synthetic | face | room +4 °C | 0.562 | 0.633 | 0% | 27% |
| synthetic | face | offset +1 °C | 0.521 | 0.638 | 0% | 54% |
| synthetic | face | noise 0.1 °C | 0.566 | 0.631 | 10% | 8% |
| synthetic | face | noise 0.2 °C | 0.556 | 0.633 | 4% | 12% |
| synthetic | face | scale ×0.9 | 0.424 | 0.589 | 0% | 20% |
| synthetic | face | scale ×1.1 | 0.474 | 0.613 | 0% | 8% |
| synthetic | face | rotate 5° | 0.460 | 0.630 | 0% | 7% |
| synthetic | face | rotate 15° | 0.433 | 0.623 | 0% | 6% |
| synthetic | tongue | clean | 0.449 | 0.505 | 0% | 0% |
| synthetic | tongue | emissivity 0.96 | 0.447 | 0.504 | 0% | 12% |
| synthetic | tongue | room +4 °C | 0.451 | 0.508 | 0% | 5% |
| synthetic | tongue | offset +1 °C | 0.444 | 0.496 | 6% | 20% |
| synthetic | tongue | noise 0.1 °C | 0.442 | 0.504 | 1% | 14% |
| synthetic | tongue | noise 0.2 °C | 0.442 | 0.507 | 8% | 16% |
| synthetic | tongue | scale ×0.9 | 0.508 | 0.496 | 29% | 15% |
| synthetic | tongue | scale ×1.1 | 0.560 | 0.495 | 30% | 10% |
| synthetic | tongue | rotate 5° | 0.509 | 0.476 | 46% | 14% |
| synthetic | tongue | rotate 15° | 0.499 | 0.515 | 40% | 12% |

| data | site | model | mean flips | worst flips | lowest AUC |
|---|---|---|---|---|---|
| real D1 | feet | v1 | 13.7% | 21% | 0.804 |
| real D1 | feet | v2 | 4.6% | 9% | 0.791 |
| synthetic | face | v1 | 1.8% | 10% | 0.424 |
| synthetic | face | v2 | 16.4% | 54% | 0.589 |
| synthetic | feet | v1 | 5.1% | 14% | 0.920 |
| synthetic | feet | v2 | 3.8% | 8% | 0.558 |
| synthetic | hands | v1 | 5.5% | 12% | 0.629 |
| synthetic | hands | v2 | 11.1% | 17% | 0.777 |
| synthetic | tongue | v1 | 17.9% | 46% | 0.442 |
| synthetic | tongue | v2 | 13.1% | 20% | 0.476 |