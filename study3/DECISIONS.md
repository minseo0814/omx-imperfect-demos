# Study 3 — Confirming the median-consensus weight on new data

Locked before any Study 3 run.

## Why

In Study 2 the pre-registered support weight (m = 1) reached 81.3 % at a 90 %
mistake rate, while the initial median-consensus weight reached 91.2 %. That
comparison was observed after the fact, so it is tested here on fresh data.

## Design

Identical to Study 2 (operator, policy, training, evaluation tasks, statistics)
except:

- Training seeds 3, 4, 5; demo set seed = 300 + 10·seed + index(p) with the
  Study 2 rate list, so no demo set overlaps Study 2 (seeds 0–2).
- Mistake rates 0.6 and 0.9.
- Methods: uniform, ours (support m = 1), ours_median, oracle_harm.

## Hypotheses (decision thresholds, exact McNemar pooled over 3 seeds)

- H5: at p = 0.9, ours_median > ours (p < 0.05).
- H6: at p = 0.9, ours_median > uniform (p < 0.05).
- Descriptive: the same two comparisons at p = 0.6; gap to oracle_harm.

If H5 fails, the README keeps the support weight as the proposed method and
reports the median result as not confirmed.
