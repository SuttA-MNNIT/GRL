# Multi-Seed LODO Domain Generalization Benchmark Report

- **Evaluated Seeds (5):** `[42, 101, 202, 303, 404]`

## 1. Held-Out Confusion Matrices & Class-Wise Metrics (Proposed Source-Only GRL)

| Held-Out Domain | TN | FP | FN | TP | LOS Prec. | LOS Rec. | NLOS Prec. | NLOS Rec. | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Domain A (Cluttered Lab) | 7500 | 0 | 1 | 7499 | 100.0% | 100.0% | 100.0% | 100.0% | 0.00% | 0.01% |
| Domain B (Narrow Hallway) | 7500 | 0 | 692 | 6808 | 91.6% | 100.0% | 100.0% | 90.8% | 0.00% | 9.23% |
| Domain C (Open-Plan Office) | 7500 | 0 | 4 | 7496 | 99.9% | 100.0% | 100.0% | 99.9% | 0.00% | 0.05% |
| Domain D (Industrial Workshop) | 3852 | 3648 | 0 | 7500 | 100.0% | 51.4% | 67.3% | 100.0% | 48.64% | 0.00% |

## 2. Cross-Environment LODO Accuracy Summary (Mean +/- Seed SD)

| Target Domain | Model | Accuracy (%) | F1-Score (%) | ROC-AUC |
|---|---|---:|---:|---:|
| Domain_A | SVM | 99.57 +/- 0.00 | 99.57 | 1.0000 |
| Domain_A | RF | 100.00 +/- 0.00 | 100.00 | 1.0000 |
| Domain_A | 1D-CNN (No DG) | 100.00 +/- 0.00 | 100.00 | 1.0000 |
| Domain_A | CNN-LSTM (No DG) | 100.00 +/- 0.00 | 100.00 | 1.0000 |
| Domain_A | CNN-LSTM (Data Aug) | 99.73 +/- 0.25 | 99.73 | 1.0000 |
| Domain_A | CNN-LSTM (Style Rand) | 99.86 +/- 0.13 | 99.86 | 1.0000 |
| Domain_A | CNN-LSTM (Deep CORAL) | 100.00 +/- 0.00 | 100.00 | 1.0000 |
| Domain_A | CNN-LSTM (MMD) | 99.99 +/- 0.03 | 99.99 | 1.0000 |
| Domain_A | Proposed (GRL) | 99.99 +/- 0.01 | 99.99 | 1.0000 |
| Domain_B | SVM | 75.80 +/- 0.00 | 74.29 | 0.9994 |
| Domain_B | RF | 74.25 +/- 1.16 | 72.41 | 0.9802 |
| Domain_B | 1D-CNN (No DG) | 95.07 +/- 0.33 | 95.06 | 1.0000 |
| Domain_B | CNN-LSTM (No DG) | 94.37 +/- 2.74 | 94.34 | 0.9997 |
| Domain_B | CNN-LSTM (Data Aug) | 88.07 +/- 7.95 | 87.65 | 0.9983 |
| Domain_B | CNN-LSTM (Style Rand) | 88.77 +/- 2.54 | 88.62 | 0.9894 |
| Domain_B | CNN-LSTM (Deep CORAL) | 95.28 +/- 1.79 | 95.27 | 0.9995 |
| Domain_B | CNN-LSTM (MMD) | 97.43 +/- 1.19 | 97.42 | 0.9977 |
| Domain_B | Proposed (GRL) | 95.39 +/- 2.75 | 95.37 | 1.0000 |
| Domain_C | SVM | 99.97 +/- 0.00 | 99.97 | 1.0000 |
| Domain_C | RF | 100.00 +/- 0.00 | 100.00 | 1.0000 |
| Domain_C | 1D-CNN (No DG) | 99.97 +/- 0.03 | 99.97 | 1.0000 |
| Domain_C | CNN-LSTM (No DG) | 99.98 +/- 0.04 | 99.98 | 1.0000 |
| Domain_C | CNN-LSTM (Data Aug) | 99.73 +/- 0.39 | 99.73 | 1.0000 |
| Domain_C | CNN-LSTM (Style Rand) | 99.84 +/- 0.06 | 99.84 | 1.0000 |
| Domain_C | CNN-LSTM (Deep CORAL) | 99.98 +/- 0.04 | 99.98 | 1.0000 |
| Domain_C | CNN-LSTM (MMD) | 99.96 +/- 0.04 | 99.96 | 1.0000 |
| Domain_C | Proposed (GRL) | 99.97 +/- 0.04 | 99.97 | 1.0000 |
| Domain_D | SVM | 68.00 +/- 0.00 | 64.35 | 1.0000 |
| Domain_D | RF | 51.40 +/- 0.07 | 36.37 | 0.8578 |
| Domain_D | 1D-CNN (No DG) | 77.47 +/- 6.42 | 76.02 | 1.0000 |
| Domain_D | CNN-LSTM (No DG) | 75.36 +/- 8.17 | 73.28 | 0.9991 |
| Domain_D | CNN-LSTM (Data Aug) | 89.30 +/- 5.77 | 89.09 | 0.9996 |
| Domain_D | CNN-LSTM (Style Rand) | 97.66 +/- 1.11 | 97.66 | 0.9999 |
| Domain_D | CNN-LSTM (Deep CORAL) | 77.30 +/- 5.76 | 75.83 | 0.9994 |
| Domain_D | CNN-LSTM (MMD) | 83.69 +/- 5.76 | 83.09 | 0.9871 |
| Domain_D | Proposed (GRL) | 75.68 +/- 6.36 | 73.86 | 0.9981 |