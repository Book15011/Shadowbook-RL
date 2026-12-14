# A5-C tables

Written by `scripts/sim/a5_report.py` from `results/sim/a5c_p2.json.gz`, `a5c_hl.json` and `a5c_hl_table.json` (commit 3467dc8).
Reading and limits: `docs/a5c_results.md`. Weakness codes: prereg §11 (i bias, ii slope, iii intervals, iv skill).

Bybit day set: V2 (confirmation, scored once); Hyperliquid: full, scored ['2025-12-16T00:00:00+00:00', '2026-04-01T00:00:00+00:00']

## Verdict

| Test | Result | Passed |
|---|---|---|
| Bybit, bursts at 300 s | 0 (R-raw) and 0 (R-ctl) slope weaknesses in 32 and 32 powered buckets | yes |
| Hyperliquid, reserved window | λ = 0.304 [−0.094, 0.695]; upper end 0.69518, limit 0.68188 | **no**: U is not below the limit |

**Joint (5.37):** not confirmed: the expanded ensemble is kept.

## Bybit: the test by model

| Model | Target | Powered buckets | Slope weaknesses | of these, broad Holm | Bias weaknesses | Powered for E2 only |
|---|---|---|---|---|---|---|
| E2 × 0.364 (candidate) | R-raw | 32 of 66 | 0 | 0 | 7 | 19 of 51 |
| E2 × 0.364 (candidate) | R-ctl | 32 of 66 | 0 | 0 | 0 | 19 of 51 |
| E2 × 1 | R-raw | 51 of 66 | 21 | 19 | 29 | 0 of 51 |
| E2 × 1 | R-ctl | 51 of 66 | 20 | 15 | 36 | 0 of 51 |
| E2 × 0.429 (sensitivity) | R-raw | 34 of 66 | 0 | 0 | 7 | 17 of 51 |
| E2 × 0.429 (sensitivity) | R-ctl | 34 of 66 | 0 | 0 | 0 | 17 of 51 |

- E2xK_R1, R-raw: slope weakness in none; bias weakness in size:1, vol:2, size_x_vol:3, size_x_vol:4, size_x_depth:3, size_x_spread:2, btc:0
- E2, R-raw: slope weakness in size:2, size:3, size:4, size:5, size_x_vol:6, size_x_vol:9, size_x_vol:11, size_x_vol:12, size_x_vol:13, size_x_vol:15, size_x_vol:16, size_x_vol:17, size_x_depth:9, size_x_depth:12, size_x_depth:15, size_x_spread:4, size_x_spread:6, size_x_spread:8, size_x_spread:10, btc:1, btc:2; bias weakness in size:2, size:3, size:4, size:5, size_x_vol:6, size_x_vol:7, size_x_vol:9, size_x_vol:10, size_x_vol:11, size_x_vol:12, size_x_vol:13, size_x_vol:14, size_x_vol:15, size_x_vol:16, size_x_vol:17, size_x_depth:6, size_x_depth:9, size_x_depth:10, size_x_depth:12, size_x_depth:13, size_x_depth:14, size_x_depth:15, size_x_depth:16, size_x_spread:4, size_x_spread:6, size_x_spread:8, size_x_spread:10, btc:1, btc:2
- no power for the candidate, R-raw: size:4, size:5, spread:1, size_x_vol:5, size_x_vol:8, size_x_vol:10, size_x_vol:11, size_x_vol:12, size_x_vol:13, size_x_vol:14, size_x_vol:15, size_x_vol:16, size_x_vol:17, size_x_depth:4, size_x_depth:5, size_x_depth:7, size_x_depth:8, size_x_depth:9, size_x_depth:10, size_x_depth:11, size_x_depth:12, size_x_depth:13, size_x_depth:14, size_x_depth:15, size_x_depth:16, size_x_depth:17, size_x_spread:1, size_x_spread:3, size_x_spread:5, size_x_spread:7, size_x_spread:8, size_x_spread:9, size_x_spread:10, size_x_spread:11
- E2xK_R1, R-ctl: slope weakness in none; bias weakness in none
- E2, R-ctl: slope weakness in size:2, size:3, size:4, size:5, size_x_vol:6, size_x_vol:9, size_x_vol:12, size_x_vol:15, size_x_vol:16, size_x_vol:17, size_x_depth:9, size_x_depth:12, size_x_depth:15, size_x_spread:4, size_x_spread:6, size_x_spread:8, size_x_spread:10, btc:0, btc:1, btc:2; bias weakness in size:1, size:2, size:3, size:4, size:5, vol:1, size_x_vol:3, size_x_vol:4, size_x_vol:6, size_x_vol:7, size_x_vol:9, size_x_vol:10, size_x_vol:11, size_x_vol:12, size_x_vol:13, size_x_vol:14, size_x_vol:15, size_x_vol:16, size_x_vol:17, size_x_depth:3, size_x_depth:6, size_x_depth:9, size_x_depth:10, size_x_depth:12, size_x_depth:13, size_x_depth:14, size_x_depth:15, size_x_depth:16, size_x_spread:2, size_x_spread:4, size_x_spread:6, size_x_spread:8, size_x_spread:10, btc:0, btc:1, btc:2
- no power for the candidate, R-ctl: size:4, size:5, spread:1, size_x_vol:5, size_x_vol:8, size_x_vol:10, size_x_vol:11, size_x_vol:12, size_x_vol:13, size_x_vol:14, size_x_vol:15, size_x_vol:16, size_x_vol:17, size_x_depth:4, size_x_depth:5, size_x_depth:7, size_x_depth:8, size_x_depth:9, size_x_depth:10, size_x_depth:11, size_x_depth:12, size_x_depth:13, size_x_depth:14, size_x_depth:15, size_x_depth:16, size_x_depth:17, size_x_spread:1, size_x_spread:3, size_x_spread:5, size_x_spread:7, size_x_spread:8, size_x_spread:9, size_x_spread:10, size_x_spread:11

## Bybit: buckets with power for E2 but not for the candidate (no power: not a test)

| Target | Bucket | Units | Slope, × 0.364 | Cost error at the median (bp) | Bias (bp) | Detectable bias / limit (bp) | Weakness, E2 |
|---|---|---|---|---|---|---|---|
| R-raw | size:4 | 77,403 | 1.02 [0.41, 1.68] | −0.05 | −0.05 [−0.46, 0.48] | 0.51 / 0.37 | i_bias, ii_slope |
| R-raw | size:5 | 19,518 | 0.94 [0.40, 1.47] | −0.24 | −0.25 [−1.27, 1.12] | 1.10 / 0.72 | i_bias, ii_slope, iv_skill |
| R-raw | size_x_vol:10 | 79,600 | 0.71 [−0.32, 1.86] | −0.39 | −0.40 [−0.65, −0.18] | 0.31 / 0.25 | i_bias |
| R-raw | size_x_vol:11 | 91,936 | −0.46 [−2.22, 1.34] | 0.32 | 0.28 [−0.10, 0.63] | 0.46 / 0.25 | i_bias, ii_slope |
| R-raw | size_x_vol:12 | 16,444 | 0.77 [0.24, 1.29] | −0.24 | −0.26 [−0.51, 0.01] | 0.37 / 0.34 | i_bias, ii_slope, iv_skill |
| R-raw | size_x_vol:13 | 27,184 | 1.18 [0.46, 1.82] | −0.43 | −0.41 [−0.81, −0.02] | 0.48 / 0.38 | i_bias, ii_slope, iv_skill |
| R-raw | size_x_vol:14 | 33,775 | 0.96 [−0.46, 2.34] | 0.34 | 0.34 [−0.44, 1.31] | 0.94 / 0.38 | i_bias |
| R-raw | size_x_vol:15 | 3,497 | 1.04 [0.55, 1.56] | −0.12 | −0.12 [−0.57, 0.34] | 0.68 / 0.64 | i_bias, ii_slope, iv_skill |
| R-raw | size_x_vol:16 | 6,378 | 0.85 [0.25, 1.52] | 0.31 | 0.28 [−0.85, 1.67] | 1.17 / 0.72 | i_bias, ii_slope, iv_skill |
| R-raw | size_x_vol:17 | 9,643 | 1.01 [0.08, 1.80] | −0.66 | −0.65 [−2.11, 1.27] | 1.60 / 0.75 | i_bias, ii_slope, iv_skill |
| R-raw | size_x_depth:9 | 178,154 | −0.15 [−1.24, 0.93] | −0.01 | −0.04 [−0.27, 0.17] | 0.26 / 0.25 | i_bias, ii_slope |
| R-raw | size_x_depth:10 | 34,637 | 1.26 [−0.37, 3.12] | −0.13 | −0.12 [−0.43, 0.19] | 0.48 / 0.25 | i_bias |
| R-raw | size_x_depth:12 | 62,351 | 0.65 [−0.11, 1.50] | −0.00 | −0.02 [−0.53, 0.61] | 0.57 / 0.36 | i_bias, ii_slope |
| R-raw | size_x_depth:13 | 10,669 | 2.80 [1.38, 4.34] | −0.27 | −0.14 [−0.83, 0.58] | 0.94 / 0.39 | i_bias |
| R-raw | size_x_depth:14 | 4,383 | 0.75 [−0.25, 1.79] | −0.18 | −0.21 [−1.01, 0.65] | 1.04 / 0.40 | i_bias, iv_skill |
| R-raw | size_x_depth:15 | 16,203 | 0.95 [0.35, 1.52] | 0.01 | −0.01 [−1.16, 1.57] | 1.21 / 0.71 | i_bias, ii_slope, iv_skill |
| R-raw | size_x_depth:16 | 2,336 | 1.76 [0.48, 3.05] | −2.26 | −2.10 [−3.63, −0.53] | 1.75 / 0.75 | i_bias, iv_skill |
| R-raw | size_x_spread:8 | 74,968 | 1.01 [0.40, 1.65] | −0.10 | −0.10 [−0.50, 0.38] | 0.48 / 0.37 | i_bias, ii_slope |
| R-raw | size_x_spread:10 | 18,436 | 0.97 [0.45, 1.49] | −0.39 | −0.40 [−1.34, 0.88] | 1.03 / 0.71 | i_bias, ii_slope, iv_skill |
| R-ctl | size:4 | 77,403 | 1.14 [0.53, 1.79] | 0.07 | 0.08 [−0.34, 0.60] | 0.51 / 0.37 | i_bias, ii_slope |
| R-ctl | size:5 | 19,518 | 0.97 [0.43, 1.50] | −0.09 | −0.09 [−1.11, 1.28] | 1.11 / 0.72 | i_bias, ii_slope, iv_skill |
| R-ctl | size_x_vol:10 | 79,600 | 0.90 [−0.14, 2.05] | −0.35 | −0.35 [−0.61, −0.13] | 0.31 / 0.25 | i_bias |
| R-ctl | size_x_vol:11 | 91,936 | −0.29 [−2.07, 1.49] | 0.34 | 0.30 [−0.08, 0.65] | 0.46 / 0.25 | i_bias |
| R-ctl | size_x_vol:12 | 16,444 | 0.92 [0.40, 1.45] | −0.11 | −0.12 [−0.37, 0.14] | 0.36 / 0.34 | i_bias, ii_slope, iv_skill |
| R-ctl | size_x_vol:13 | 27,184 | 1.30 [0.58, 1.94] | −0.29 | −0.27 [−0.67, 0.11] | 0.48 / 0.38 | i_bias |
| R-ctl | size_x_vol:14 | 33,775 | 1.07 [−0.32, 2.44] | 0.44 | 0.45 [−0.33, 1.42] | 0.95 / 0.38 | i_bias |
| R-ctl | size_x_vol:15 | 3,497 | 1.07 [0.58, 1.59] | −0.03 | −0.02 [−0.48, 0.45] | 0.68 / 0.64 | i_bias, ii_slope, iv_skill |
| R-ctl | size_x_vol:16 | 6,378 | 0.86 [0.26, 1.53] | 0.47 | 0.44 [−0.69, 1.84] | 1.18 / 0.72 | i_bias, ii_slope, iv_skill |
| R-ctl | size_x_vol:17 | 9,643 | 1.04 [0.10, 1.83] | −0.48 | −0.47 [−1.93, 1.46] | 1.60 / 0.75 | i_bias, ii_slope, iv_skill |
| R-ctl | size_x_depth:9 | 178,154 | 0.06 [−1.04, 1.14] | 0.02 | −0.01 [−0.23, 0.20] | 0.26 / 0.25 | i_bias, ii_slope |
| R-ctl | size_x_depth:10 | 34,637 | 1.48 [−0.14, 3.34] | −0.09 | −0.07 [−0.39, 0.23] | 0.48 / 0.25 | i_bias |
| R-ctl | size_x_depth:12 | 62,351 | 0.77 [0.01, 1.61] | 0.12 | 0.10 [−0.40, 0.74] | 0.56 / 0.36 | i_bias, ii_slope |
| R-ctl | size_x_depth:13 | 10,669 | 2.96 [1.55, 4.50] | −0.16 | −0.02 [−0.71, 0.70] | 0.94 / 0.39 | i_bias |
| R-ctl | size_x_depth:14 | 4,383 | 0.85 [−0.12, 1.89] | −0.07 | −0.08 [−0.90, 0.79] | 1.05 / 0.40 | i_bias, iv_skill |
| R-ctl | size_x_depth:15 | 16,203 | 0.98 [0.38, 1.55] | 0.16 | 0.16 [−1.00, 1.73] | 1.21 / 0.71 | i_bias, ii_slope, iv_skill |
| R-ctl | size_x_depth:16 | 2,336 | 1.77 [0.50, 3.07] | −2.12 | −1.95 [−3.48, −0.38] | 1.75 / 0.75 | i_bias, iv_skill |
| R-ctl | size_x_spread:8 | 74,968 | 1.13 [0.53, 1.77] | 0.02 | 0.03 [−0.37, 0.51] | 0.48 / 0.37 | i_bias, ii_slope |
| R-ctl | size_x_spread:10 | 18,436 | 1.00 [0.47, 1.52] | −0.24 | −0.24 [−1.19, 1.04] | 1.03 / 0.71 | i_bias, ii_slope, iv_skill |

## Bursts at 300 s: realised and predicted by size

| Target | Bucket | Units | Realised (bp) | E2 | E2 × 0.364 | Bias of × 0.364 | Slope, × 0.364 | Slope, E2 | Powered, × 0.364 | Powered, E2 | Weakness, × 0.364 | Weakness, E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-raw | all:0 | 3,808,479 | 0.30 [0.24, 0.35] | 0.39 | 0.14 | 0.16 [0.10, 0.21] | 1.01 [0.83, 1.22] | 0.37 [0.30, 0.44] | yes | yes | — | — |
| R-raw | size:0 | 2,172,883 | 0.22 [0.16, 0.28] | 0.20 | 0.07 | 0.15 [0.09, 0.21] | 2.63 [1.98, 3.31] | 0.96 [0.72, 1.20] | yes | yes | — | — |
| R-raw | size:1 | 740,916 | 0.60 [0.46, 0.73] | 0.79 | 0.29 | 0.31 [0.18, 0.45] | 1.63 [0.28, 3.08] | 0.59 [0.10, 1.12] | yes | yes | i_bias | — |
| R-raw | size:2 | 570,445 | 0.59 [0.46, 0.73] | 1.33 | 0.48 | 0.11 [−0.02, 0.24] | 0.60 [−0.26, 1.56] | 0.22 [−0.10, 0.57] | yes | yes | — | i_bias, ii_slope |
| R-raw | size:3 | 227,314 | 0.84 [0.66, 1.01] | 2.36 | 0.86 | −0.02 [−0.20, 0.15] | 0.33 [−0.45, 1.15] | 0.12 [−0.16, 0.42] | yes | yes | — | i_bias, ii_slope |
| R-raw | size:4 | 77,403 | 1.43 [1.01, 1.97] | 4.06 | 1.48 | −0.05 [−0.46, 0.48] | 1.02 [0.41, 1.68] | 0.37 [0.15, 0.61] | no | yes | — | i_bias, ii_slope |
| R-raw | size:5 | 19,518 | 2.62 [1.58, 4.02] | 7.89 | 2.87 | −0.25 [−1.27, 1.12] | 0.94 [0.40, 1.47] | 0.34 [0.14, 0.54] | no | yes | — | i_bias, ii_slope, iv_skill |
| R-ctl | all:0 | 3,808,479 | 0.17 [0.12, 0.22] | 0.39 | 0.14 | 0.03 [−0.02, 0.08] | 1.04 [0.86, 1.25] | 0.38 [0.31, 0.45] | yes | yes | — | — |
| R-ctl | size:0 | 2,172,883 | 0.10 [0.04, 0.16] | 0.20 | 0.07 | 0.03 [−0.03, 0.09] | 1.82 [1.17, 2.51] | 0.66 [0.42, 0.91] | yes | yes | — | — |
| R-ctl | size:1 | 740,916 | 0.38 [0.25, 0.51] | 0.79 | 0.29 | 0.09 [−0.04, 0.22] | 1.74 [0.39, 3.18] | 0.63 [0.14, 1.16] | yes | yes | — | i_bias |
| R-ctl | size:2 | 570,445 | 0.46 [0.33, 0.59] | 1.33 | 0.48 | −0.03 [−0.15, 0.11] | 0.89 [0.03, 1.86] | 0.32 [0.01, 0.68] | yes | yes | — | i_bias, ii_slope |
| R-ctl | size:3 | 227,314 | 0.87 [0.70, 1.04] | 2.36 | 0.86 | 0.01 [−0.17, 0.18] | 0.54 [−0.25, 1.35] | 0.19 [−0.09, 0.49] | yes | yes | — | i_bias, ii_slope |
| R-ctl | size:4 | 77,403 | 1.55 [1.13, 2.10] | 4.06 | 1.48 | 0.08 [−0.34, 0.60] | 1.14 [0.53, 1.79] | 0.42 [0.19, 0.65] | no | yes | — | i_bias, ii_slope |
| R-ctl | size:5 | 19,518 | 2.78 [1.75, 4.18] | 7.89 | 2.87 | −0.09 [−1.11, 1.28] | 0.97 [0.43, 1.50] | 0.35 [0.16, 0.55] | no | yes | — | i_bias, ii_slope, iv_skill |

## 5-minute flow (P2-A): realised and predicted by size

| Target | Bucket | Units | Realised (bp) | E2 | E2 × 0.364 | Bias of × 0.364 | Slope, × 0.364 | Slope, E2 | Powered, × 0.364 | Powered, E2 | Weakness, × 0.364 | Weakness, E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-raw | all:0 | 23,960 | 5.76 [5.28, 6.30] | 7.34 | 2.67 | 3.09 [2.73, 3.48] | 3.04 [2.82, 3.28] | 1.11 [1.02, 1.19] | yes | yes | i_bias, ii_slope | — |
| R-raw | size:0 | 5,239 | 0.96 [0.77, 1.14] | 2.35 | 0.85 | 0.11 [−0.06, 0.27] | 1.27 [0.83, 1.70] | 0.46 [0.30, 0.62] | no | yes | — | i_bias, ii_slope |
| R-raw | size:1 | 4,800 | 2.74 [2.40, 3.09] | 4.54 | 1.65 | 1.09 [0.84, 1.35] | 1.97 [1.49, 2.41] | 0.72 [0.54, 0.87] | yes | yes | i_bias, ii_slope | i_bias |
| R-raw | size:2 | 4,758 | 4.36 [3.93, 4.82] | 6.41 | 2.33 | 2.03 [1.70, 2.38] | 1.87 [1.55, 2.27] | 0.68 [0.56, 0.82] | yes | yes | i_bias, ii_slope | i_bias |
| R-raw | size:3 | 4,511 | 6.88 [6.21, 7.61] | 9.06 | 3.29 | 3.59 [3.10, 4.11] | 2.38 [2.05, 2.69] | 0.86 [0.75, 0.98] | yes | yes | i_bias, ii_slope | — |
| R-raw | size:4 | 4,652 | 14.64 [13.25, 16.09] | 15.15 | 5.51 | 9.13 [8.10, 10.27] | 3.59 [3.14, 4.09] | 1.31 [1.14, 1.49] | no | yes | — | — |
| R-ctl | all:0 | 23,960 | 5.97 [5.49, 6.50] | 7.34 | 2.67 | 3.30 [2.95, 3.68] | 3.10 [2.87, 3.33] | 1.13 [1.05, 1.21] | yes | yes | i_bias, ii_slope | — |
| R-ctl | size:0 | 5,239 | 0.99 [0.81, 1.17] | 2.35 | 0.85 | 0.14 [−0.03, 0.30] | 1.29 [0.86, 1.73] | 0.47 [0.31, 0.63] | yes | yes | — | i_bias, ii_slope |
| R-ctl | size:1 | 4,800 | 2.89 [2.56, 3.23] | 4.54 | 1.65 | 1.24 [0.99, 1.49] | 1.97 [1.49, 2.40] | 0.72 [0.54, 0.87] | yes | yes | i_bias, ii_slope | i_bias |
| R-ctl | size:2 | 4,758 | 4.54 [4.12, 5.00] | 6.41 | 2.33 | 2.21 [1.88, 2.56] | 1.88 [1.55, 2.28] | 0.68 [0.56, 0.83] | yes | yes | i_bias, ii_slope | i_bias |
| R-ctl | size:3 | 4,511 | 7.17 [6.49, 7.89] | 9.06 | 3.29 | 3.88 [3.39, 4.39] | 2.40 [2.09, 2.71] | 0.87 [0.76, 0.99] | yes | yes | i_bias, ii_slope | — |
| R-ctl | size:4 | 4,652 | 15.06 [13.68, 16.50] | 15.15 | 5.51 | 9.55 [8.52, 10.67] | 3.61 [3.16, 4.11] | 1.31 [1.15, 1.49] | no | yes | — | — |

## 1-minute flow (P2-A): realised and predicted by size

| Target | Bucket | Units | Realised (bp) | E2 | E2 × 0.364 | Bias of × 0.364 | Slope, × 0.364 | Slope, E2 | Powered, × 0.364 | Powered, E2 | Weakness, × 0.364 | Weakness, E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-raw | all:0 | 120,073 | 2.45 [2.27, 2.64] | 3.80 | 1.38 | 1.06 [0.96, 1.18] | 2.02 [1.93, 2.13] | 0.74 [0.70, 0.77] | yes | yes | i_bias, ii_slope | i_bias, ii_slope |
| R-raw | size:0 | 27,215 | 0.49 [0.42, 0.56] | 1.11 | 0.40 | 0.09 [0.04, 0.13] | 1.56 [1.25, 1.82] | 0.57 [0.45, 0.66] | yes | yes | — | i_bias, ii_slope |
| R-raw | size:1 | 24,770 | 1.32 [1.20, 1.44] | 2.20 | 0.80 | 0.52 [0.44, 0.60] | 1.74 [1.42, 2.05] | 0.63 [0.52, 0.74] | yes | yes | i_bias, ii_slope | i_bias, ii_slope |
| R-raw | size:2 | 22,986 | 2.06 [1.89, 2.23] | 3.20 | 1.16 | 0.90 [0.80, 1.00] | 1.71 [1.45, 1.94] | 0.62 [0.53, 0.71] | yes | yes | i_bias, ii_slope | i_bias, ii_slope |
| R-raw | size:3 | 22,439 | 2.98 [2.75, 3.23] | 4.59 | 1.67 | 1.31 [1.18, 1.46] | 1.64 [1.48, 1.81] | 0.60 [0.54, 0.66] | yes | yes | i_bias, ii_slope | i_bias, ii_slope |
| R-raw | size:4 | 22,663 | 5.90 [5.42, 6.39] | 8.62 | 3.14 | 2.76 [2.48, 3.06] | 2.20 [2.01, 2.39] | 0.80 [0.73, 0.87] | yes | yes | i_bias, ii_slope | i_bias |
| R-ctl | all:0 | 120,073 | 2.56 [2.38, 2.76] | 3.80 | 1.38 | 1.18 [1.08, 1.29] | 2.09 [1.99, 2.20] | 0.76 [0.72, 0.80] | yes | yes | i_bias, ii_slope | i_bias |
| R-ctl | size:0 | 27,215 | 0.51 [0.45, 0.57] | 1.11 | 0.40 | 0.10 [0.06, 0.15] | 1.56 [1.26, 1.80] | 0.57 [0.46, 0.66] | yes | yes | — | i_bias, ii_slope |
| R-ctl | size:1 | 24,770 | 1.37 [1.25, 1.49] | 2.20 | 0.80 | 0.57 [0.50, 0.65] | 1.77 [1.44, 2.08] | 0.64 [0.52, 0.76] | yes | yes | i_bias, ii_slope | i_bias, ii_slope |
| R-ctl | size:2 | 22,986 | 2.15 [1.99, 2.32] | 3.20 | 1.16 | 0.99 [0.89, 1.09] | 1.73 [1.47, 1.95] | 0.63 [0.54, 0.71] | yes | yes | i_bias, ii_slope | i_bias, ii_slope |
| R-ctl | size:3 | 22,439 | 3.15 [2.91, 3.40] | 4.59 | 1.67 | 1.48 [1.34, 1.63] | 1.69 [1.53, 1.86] | 0.61 [0.56, 0.68] | yes | yes | i_bias, ii_slope | i_bias, ii_slope |
| R-ctl | size:4 | 22,663 | 6.17 [5.69, 6.67] | 8.62 | 3.14 | 3.03 [2.75, 3.34] | 2.24 [2.05, 2.43] | 0.81 [0.74, 0.88] | yes | yes | i_bias, ii_slope | i_bias |

## Hyperliquid: gate, reliability and sensitivities

| Item | Value |
|---|---|
| Blind gate (30 effective clusters, 100 masters) | 508 clusters, 510 masters: passed |
| Metaorders, days | 7,587, 106 |
| Reliability | True (width ratio 1.01, without the 3 largest clusters 0.334, upper-reach ratio 1.05) |
| λ, primary | 0.304 [−0.094, 0.695] |
| U below 1 / below 0.715 (the 0.429 sensitivity) | True / True |
| λ, master-day weighting | 0.325 [−0.164, 0.805]; gate True, reliable True, U below the limit False |
| Taker volume with a mapped account (target 90%) | 69.5% — **logged deviation from 5.4** |
| Days below 1,430 book snapshots (kept) | 2025-12-15 (1376) — **logged deviation from 5.13** |

| Subset | Metaorders | Masters | λ |
|---|---|---|---|
| one-day masters | 321 | 293 | 0.38 [−0.26, 0.99] |
| multi-day masters | 7266 | 217 | 0.19 [−0.17, 0.55] |
| 2025-12 | 1027 | 95 | 0.05 [−1.23, 1.33] |
| 2026-01 | 2094 | 201 | 1.41 [−0.10, 2.92] |
| 2026-02 | 2632 | 203 | 0.18 [−0.47, 0.83] |
| 2026-03 | 1834 | 218 | 0.05 [−0.62, 0.72] |

## Hyperliquid: residual bias by stratum (bp; positive = the model under-predicts)

| Stratum | Metaorders | λ weight | λ | Mean cost | E2 predicts | Residual, × 0.364 | Residual, × 0.429 | Residual, E2 |
|---|---|---|---|---|---|---|---|---|
| all | 7587 | 100% | 0.30 [−0.09, 0.70] | 1.42 | 3.27 | 0.23 [−0.88, 1.34] | 0.02 [−1.09, 1.12] | −1.85 [−2.96, −0.74] |
| aggressive_ge_0.8 | 3674 | 88% | 0.40 [−0.03, 0.83] | 1.65 | 3.27 | 0.46 [−0.72, 1.64] | 0.24 [−0.93, 1.42] | −1.62 [−2.81, −0.43] |
| mixed_0.2_0.8 | 3312 | 12% | −0.40 [−1.18, 0.44] | −0.36 | 3.29 | −1.56 [−4.26, 1.15] | −1.77 [−4.49, 0.94] | −3.65 [−6.47, −0.83] |
| passive_lt_0.2 | 601 | 0% | −2.16 [−10.04, 52.29] | −4.95 | 1.67 | −5.56 [−14.01, 2.90] | −5.66 [−14.08, 2.75] | −6.62 [−14.73, 1.49] |
| drift_T1_against | 3156 | 42% | −0.08 [−0.85, 0.76] | 0.75 | 3.52 | −0.53 [−2.79, 1.73] | −0.76 [−3.02, 1.50] | −2.76 [−5.06, −0.47] |
| drift_T2_middle | 1891 | 22% | 0.25 [−0.39, 0.89] | 1.07 | 2.77 | 0.06 [−1.53, 1.65] | −0.12 [−1.71, 1.47] | −1.70 [−3.30, −0.10] |
| drift_T3_with | 2540 | 35% | 0.79 [0.20, 1.34] | 2.54 | 3.44 | 1.29 [−0.60, 3.17] | 1.06 [−0.82, 2.94] | −0.90 [−2.77, 0.97] |
| aggressive_x_drift_T1 | 1509 | 36% | 0.00 [−0.89, 0.98] | 1.00 | 3.50 | −0.27 [−2.82, 2.27] | −0.50 [−3.05, 2.05] | −2.50 [−5.09, 0.08] |
| aggressive_x_drift_T2 | 1005 | 19% | 0.43 [−0.25, 1.11] | 1.54 | 2.72 | 0.54 [−1.11, 2.20] | 0.37 [−1.29, 2.02] | −1.19 [−2.85, 0.47] |
| aggressive_x_drift_T3 | 1160 | 32% | 0.83 [0.25, 1.39] | 2.52 | 3.51 | 1.25 [−0.67, 3.17] | 1.02 [−0.90, 2.94] | −0.98 [−2.89, 0.93] |
