# Corrections (Round-03, 2026-12-07)

Two corrections produced during Round-03. Both are applied in the working
checkout (`cellseg-plan/docs/RESULTS.md`); this file makes them visible on the
remote immediately, because the final follow-up commit could not be pushed
(TLS handshake failure to github.com at 15:30–15:40 CST on 2026-12-07).

## 1. RESULTS.md §3.6 — the "about 85%" same-instance-pair figure is retired

The sentence "about 85% of training windows are same-instance pairs" has no
primary source in the project record and does not reproduce. Measured on the
train split (688 tiles, D4 eight views, real training geometry):

- 94.54% of **supervised windows** are the all-same partition (class 0);
- cell-pair same-instance mean: **96.6%**;
- val 93.66%, test 94.59%.

Qualitative conclusion is unchanged (the pair prior is strongly biased toward
"same group"); the numeric value must not be cited. Evidence:
`data/round-03/prior_train.json` (outside this repository) and
`docs/02-轮次记录/round-03/数据包.md` §1.

## 2. RESULTS.md §6 — two different window statistics must not be conflated

- **32.0%** = predicted-side statistic: windows per tile that reach the decoder's
  trust threshold (897.1 of 2,808.8 on average);
- **21.5%** = GT label rule coverage: supervised windows among all windows
  (327,564 of 1,521,369 on validation).

They are different quantities and neither implies the other.

## Pending

Commit `8a9124e` (RESULTS.md text for correction 1) is local-only until the
network recovers; no history rewrite is needed, a plain push will do.
