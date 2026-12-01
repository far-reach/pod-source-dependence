## table1_sources

| Source | Role | Images | Parent photographs | Test images | Test parents | Test cracks | Longest test crack (px) |
|---|---|---|---|---|---|---|---|
| DeepCrack | test | 443 | 143 | 89 | 27 | 234 | 1719 |
| Masonry | test | 240 | 76 | 48 | 17 | 99 | 746 |
| Crack500 | test | 3,126 | 442 | 628 | 93 | 1,165 | 1532 |
| Volker | test | 427 | 58 | 85 | 12 | 127 | 876 |
| CFD | test | 118 | 118 | 24 | 24 | 59 | 1205 |
| GAPS384 | test | 383 | 239 | 77 | 44 | 223 | 714 |
| Ceramic | test | 100 | 100 | 20 | 20 | 76 | 1185 |
| CrackTree200 | training only | 175 | 175 | - | - | - | - |
| Rissbilder | training only | 2,736 | 180 | - | - | - | - |
| SDNET2018 | training only | 1,411 | 104 | - | - | - | - |
| Total |  | 9,159 | 1,635 | 971 | 237 | 1,983 |  |

## table2_detection

| Source | IoU in-source | IoU drop | Missed, in / out, τ = 0.5 | Difference, τ = 0.5 | Missed, in / out, τ = 0.25 | Difference, τ = 0.25 | Coverage difference | Mode |
|---|---|---|---|---|---|---|---|---|
| DeepCrack | 0.690 | 0.046 (5) | 0.025 / 0.049 | +0.024 (1) | 0.010 / 0.023 | +0.014 (2) | -0.004 (0) | boundary degradation |
| Masonry | 0.652 | 0.475 (5) | 0.228 / 0.738 | +0.510 (5) | 0.166 / 0.673 | +0.507 (5) | -0.464 (5) | detection failure |
| Crack500 | 0.620 | 0.407 (5) | 0.099 / 0.745 | +0.646 (5) | 0.051 / 0.496 | +0.446 (5) | -0.462 (5) | detection failure |
| Volker | 0.564 | 0.065 (5) | 0.138 / 0.379 | +0.242 (5) | 0.023 / 0.025 | +0.002 (0) | -0.079 (5) | coverage degradation |
| CFD | 0.482 | 0.018 (2) | 0.154 / 0.182 | +0.027 (1) | 0.059 / 0.082 | +0.023 (1) | -0.009 (2) | near-null |
| GAPS384 | 0.401 | 0.228 (5) | 0.218 / 0.592 | +0.374 (5) | 0.093 / 0.497 | +0.404 (5) | -0.272 (5) | detection failure |
| Ceramic | 0.217 | 0.060 (4) | 0.623 / 0.703 | +0.080 (3) | 0.352 / 0.555 | +0.203 (4) | -0.105 (5) | floor-masked shift |
| Mean of 7 sources | 0.518 | 0.186 | 0.212 / 0.484 | +0.272 | 0.108 / 0.336 | +0.228 | -0.199 |  |

## table3_pod

| τ | Source | a50 in | a50 out | a90 in | a90 out | a90/95 in | a90/95 out | Held-out fit not converged | a90 inflation |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | DeepCrack | 4 (5) | 3 (5) | 75 (5) | 112 (5) | 150 (5) | 279 (5) | 0 | 1.46 (5) |
| 0.5 | Masonry | 15 (5) | - (0) | 629 (2) | - (0) | - (0) | - (0) | 2 | - |
| 0.5 | Crack500 | 23 (5) | - (0) | 416 (5) | - (0) | 550 (5) | - (0) | 1 | - |
| 0.5 | Volker | 171 (5) | 314 (5) | 468 (5) | - (0) | 658 (5) | - (0) | 0 | - |
| 0.5 | CFD | 14 (5) | 17 (5) | 966 (3) | 1187 (1) | - (0) | - (0) | 0 | - |
| 0.5 | GAPS384 | 14 (5) | 427 (2) | - (0) | - (0) | - (0) | - (0) | 0 | - |
| 0.5 | Ceramic | 794 (5) | 571 (2) | - (0) | - (0) | - (0) | - (0) | 0 | - |
| 0.25 | DeepCrack | 4 (5) | 3 (5) | 47 (5) | 52 (5) | 80 (5) | 117 (5) | 0 | 1.20 (5) |
| 0.25 | Masonry | 13 (5) | - (0) | 348 (3) | - (0) | 694 (1) | - (0) | 2 | - |
| 0.25 | Crack500 | 17 (5) | 266 (5) | 183 (5) | - (0) | 230 (5) | - (0) | 0 | - |
| 0.25 | Volker | 80 (5) | 86 (5) | 133 (5) | 148 (5) | 229 (5) | 244 (5) | 0 | 1.06 (5) |
| 0.25 | CFD | 17 (5) | 17 (5) | 482 (5) | 414 (3) | - (0) | - (0) | 0 | 0.78 (3) |
| 0.25 | GAPS384 | 15 (5) | 205 (5) | 160 (5) | - (0) | 303 (4) | - (0) | 0 | - |
| 0.25 | Ceramic | 142 (5) | 417 (5) | - (0) | - (0) | - (0) | - (0) | 0 | - |

## table4_width

| Source | Matched cracks per seed | Held-out / in-source width | Range over seeds | Seeds above 1 / below 1 | Predicted / annotated, in-source |
|---|---|---|---|---|---|
| GAPS384 | 56 | 1.25 | 1.13 to 1.33 | 5 / 0 | 1.45 |
| DeepCrack | 149 | 1.11 | 1.08 to 1.16 | 5 / 0 | 1.35 |
| CFD | 24 | 1.09 | 1.05 to 1.11 | 5 / 0 | - |
| Ceramic | 14 | 0.99 | 0.94 to 1.05 | 0 / 1 | 1.17 |
| Masonry | 25 | 0.90 | 0.86 to 0.95 | 0 / 3 | 1.12 |
| Volker | 60 | 0.89 | 0.88 to 0.91 | 0 / 5 | - |
| Crack500 | 291 | 0.72 | 0.69 to 0.76 | 0 / 5 | 1.45 |

## tableA1_correlation

| In-source measure | Loss on transfer | Spearman (p) | Pearson (p) | Spearman, single seeds |
|---|---|---|---|---|
| IoU | IoU drop | 0.21 (0.66) | 0.38 (0.40) | 0.11 to 0.43 |
| IoU | IoU drop / in-source IoU | 0.11 (0.84) | 0.11 (0.82) | -0.07 to 0.11 |
| IoU | Missed length difference, τ = 0.5 | 0.04 (0.96) | 0.33 (0.49) | 0.04 to 0.18 |
| IoU | Missed length difference, τ = 0.25 | 0.04 (0.96) | 0.03 (0.94) | 0.00 to 0.21 |
| IoU | Coverage loss | -0.04 (0.96) | 0.25 (0.60) | -0.07 to 0.11 |
| Coverage | Coverage loss | -0.21 (0.66) | 0.10 (0.84) | -0.21 to -0.07 |
| Missed length, τ = 0.5 | Missed length difference, τ = 0.5 | 0.18 (0.71) | -0.19 (0.77) | -0.29 to 0.18 |
| Missed length, τ = 0.25 | Missed length difference, τ = 0.25 | 0.61 (0.17) | 0.29 (0.60) | 0.43 to 0.71 |
