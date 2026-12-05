# Final saved-array E2/E3 ten-seed versus baseline scoring preregistration

Created 2026-10-31 before this scoring run. This fresh release supersedes earlier saved-array scoring attempts, which are preserved unchanged. This supplementary analysis does not modify locked Task D or Task E evidence.

## Population and inputs
Use the 657 origins (2024-01-08 through 2025-10-25), 110 cells, three-class labels, and saved probabilities from the extension execution root. Score all ten saved E2 and ten saved E3 probabilities: seeds 42, 101, 202, 303, 404 from `predictions_3class_E0_E3/` and seeds 505, 606, 707, 808, 909 from completed Task D CPU extension run folders. Include saved test arrays for cell climatology, smoothed seismicity, persistence, logistic regression, and gradient boosting. No training, tuning, or label changes.

## Metrics and thresholds
Use the pinned Task B scorer definitions from `new_forecast_extension_20261026T124318Z_taskB/analyze_saved_outputs.py` for M>=6 (class-2 probability and label y>=2): binary Brier, natural-log loss with epsilon 1e-15, and stable rank-wise average precision including the source implementation's tie handling. Information gain for every row is `cell climatology M>=6 log loss - model M>=6 log loss` in nats per region-day. Use E2 threshold 0.40 and E3 threshold 0.45, fixed from the locked Task D validation-only family selection. Use each baseline's saved validation-selected threshold in `metrics_taskB/{model}_metrics.json`. Do not tune on extension labels.

Report all ten E2/E3 seed rows and arithmetic ten-seed mean rows, plus five deterministic baseline rows, using the exact Task E v2 `results_table.csv` column schema. Recompute rows uniformly from saved arrays. The Molchan column follows the existing Task E endpoint exactly: all 1,268 unique USGS IDs in `metrics_taskB/unique_events_in_origin_window.csv`, without a magnitude filter, event alarm at its recorded origin-day/cell, and the same single-operating-point area/area-skill formula. This is distinct from the M>=6 threshold-recall endpoint.

## Paired bootstrap
For the ten-seed mean-probability forecast versus cell climatology, calculate percentile 95% intervals for model-minus-climatology M>=6 Brier, log loss, average precision, threshold recall, and cell-day alarm fraction using 2,000 paired replicates (RNG seed 20261031). Resample circular 365-origin temporal blocks until 657 origins are drawn, plus the 16 fixed non-overlapping 3x3 tiles with replacement on the 11x10 grid; use the same sampled indices for model and climatology. Define information-gain intervals as the sign-reversed log-loss-difference intervals. For Molchan area skill, use 2,000 paired resamples of the 1,268 unique event IDs with replacement and hold the full-test alarm fractions fixed.

For AP or recall replicates with zero positive support, mark the metric undefined and omit that replicate from its percentile interval. Report valid and undefined replicate counts for every interval. If fewer than 100 valid replicates remain for a metric, report the interval as unavailable. These intervals are conditional on saved forecasts; no significance test is planned.

## Output integrity
Run a reproducible scorer saved in this new folder. Use exclusive file creation for every output. Record and verify the preregistration SHA-256. Do not modify any existing evidence, preregistration, saved array, checkpoint, or previous scoring output.
