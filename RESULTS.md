| 정책 | 시연 수 | seed별 성공(/200) | 평균 성공률 | Wilson 95% (600회) |
|---|---|---|---|---|
| MLP 단일 action | 10 | 1, 0, 0 | 0.2% | 0.0–0.9% |
| MLP 단일 action | 30 | 11, 5, 2 | 3.0% | 1.9–4.7% |
| MLP 단일 action | 100 | 10, 2, 16 | 4.7% | 3.2–6.7% |
| MLP 단일 action | 300 | 4, 16, 6 | 4.3% | 3.0–6.3% |
| MLP + action chunk 8 | 10 | 12, 24, 19 | 9.2% | 7.1–11.7% |
| MLP + action chunk 8 | 30 | 163, 157, 163 | 80.5% | 77.1–83.5% |
| MLP + action chunk 8 | 100 | 195, 196, 196 | 97.8% | 96.3–98.7% |
| MLP + action chunk 8 | 300 | 200, 199, 200 | 99.8% | 99.1–100.0% |

| 시연 수 | seed | 단일만 성공 | chunk만 성공 | exact McNemar p |
|---|---|---|---|---|
| 10 | 0 | 0 | 11 | 0.00098 |
| 10 | 1 | 0 | 24 | 1.2e-07 |
| 10 | 2 | 0 | 19 | 3.8e-06 |
| 30 | 0 | 0 | 152 | 3.5e-46 |
| 30 | 1 | 1 | 153 | 1.4e-44 |
| 30 | 2 | 0 | 161 | 6.8e-49 |
| 100 | 0 | 0 | 185 | 4.1e-56 |
| 100 | 1 | 0 | 194 | 8e-59 |
| 100 | 2 | 0 | 180 | 1.3e-54 |
| 300 | 0 | 0 | 196 | 2e-59 |
| 300 | 1 | 0 | 183 | 1.6e-55 |
| 300 | 2 | 0 | 194 | 8e-59 |

| 정책 | 조건 | 수준 | seed별 성공(/200) |
|---|---|---|---|
| MLP 단일 action | noise | 0.0 | 4, 16, 6 |
| MLP 단일 action | noise | 0.01 | 24, 36, 39 |
| MLP 단일 action | noise | 0.02 | 39, 52, 69 |
| MLP 단일 action | noise | 0.05 | 52, 31, 60 |
| MLP + action chunk 8 | noise | 0.0 | 200, 199, 200 |
| MLP + action chunk 8 | noise | 0.01 | 200, 199, 200 |
| MLP + action chunk 8 | noise | 0.02 | 200, 199, 200 |
| MLP + action chunk 8 | noise | 0.05 | 199, 194, 200 |
| MLP 단일 action | delay | 0 | 4, 16, 6 |
| MLP 단일 action | delay | 1 | 0, 0, 0 |
| MLP 단일 action | delay | 2 | 1, 0, 0 |
| MLP 단일 action | delay | 4 | 1, 0, 1 |
| MLP + action chunk 8 | delay | 0 | 200, 199, 200 |
| MLP + action chunk 8 | delay | 1 | 200, 199, 200 |
| MLP + action chunk 8 | delay | 2 | 200, 198, 200 |
| MLP + action chunk 8 | delay | 4 | 200, 196, 200 |

| 조건 (탐색적 ablation 포함) | 시연 수 | seed별 성공(/200) | 평균 |
|---|---|---|---|
| 단일 action · 그리퍼 MSE | 30 | 11, 5, 2 | 3.0% |
| 단일 action · 그리퍼 MSE | 100 | 10, 2, 16 | 4.7% |
| 단일 action · 그리퍼 MSE | 300 | 4, 16, 6 | 4.3% |
| 단일 action · 그리퍼 BCE (E2) | 30 | 23, 10, 25 | 9.7% |
| 단일 action · 그리퍼 BCE (E2) | 100 | 15, 31, 34 | 13.3% |
| 단일 action · 그리퍼 BCE (E2) | 300 | 36, 57, 72 | 27.5% |
| chunk 8 · ensembling 없음 (E1) | 30 | 1, 0, 4 | 0.8% |
| chunk 8 · ensembling 없음 (E1) | 100 | 13, 3, 3 | 3.2% |
| chunk 8 · ensembling 없음 (E1) | 300 | 16, 1, 14 | 5.2% |
| chunk 8 · temporal ensembling | 30 | 163, 157, 163 | 80.5% |
| chunk 8 · temporal ensembling | 100 | 195, 196, 196 | 97.8% |
| chunk 8 · temporal ensembling | 300 | 200, 199, 200 | 99.8% |
