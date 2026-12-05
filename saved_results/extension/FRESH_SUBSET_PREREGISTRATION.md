# Saved-array bootstrap preregistration

Created before scoring. This is a new analysis specification; no training, tuning, or simulation will be performed.

## Inputs and subsets
Use only saved probability arrays and labels from the frozen extension release and its accepted CPU continuation. The fresh-target subset is origins 2025-01-07 through 2025-10-25 inclusive (292 origins, 110 cells); the full extension is 657 origins. Metrics are binary M>=6 using class-2 probability and labels. Forecasts: E2 and E3 ten-seed mean-probability ensembles, cell climatology, spatially smoothed cell climatology, raw ETAS, temperature-calibrated ETAS, spatial-background ETAS.

## Primary estimand and bootstrap
Primary comparison is forecast minus cell climatology for the E2 and E3 ensembles and each of the three ETAS forecasts. Metrics: Brier score, direct binary log loss (probabilities clipped to [1e-15,1-1e-15]), scikit-learn average precision, corrected information gain (cell-climatology log loss minus forecast log loss), recall at each forecast's fixed validation threshold, and alarm fraction at that threshold. Use paired resampling with 2,000 replicates, circular contiguous temporal blocks sampled with replacement until the subset length is reached, and 3x3 grid-cell spatial tiles sampled with replacement until 110 cells are reached. The primary temporal block length is 60 origins for both subsets. Sensitivity block lengths are 30 and 90 for the fresh subset; full-extension block lengths are 365 and 60. Additionally reproduce the earlier 292-origin subset block setting, explicitly labelled degenerate temporal blocks.

Use fixed NumPy generator seed 20261031. In each replicate independently draw temporal block starts and spatial tiles; apply the same origin and cell multiplicities to forecast and climatology. Compute percentile 95% intervals. Record valid and undefined draws per metric. Thresholds: E2=0.40, E3=0.45, cell climatology=0.429550439119339, smoothed climatology=0.20308952033519745, and all ETAS=0.18. Threshold recall is based on each forecast's stated threshold, including the climatology's own validation-selected threshold; differences are forecast recall minus climatology recall. AP ties follow sklearn average_precision_score on the resampled weighted observations.

## Subset point metrics and seed groups
Report 292-origin point metrics for E2/E3 arithmetic mean of ten seed-level scores, E2/E3 ten-seed ensemble, climatology, smoothed climatology, and three ETAS forecasts. Compare the arithmetic-mean and ensemble E2/E3 Brier, log loss, AP with the previously published subset table values. Report old-five/new-five seed-group metrics from the same subset if sufficient saved arrays permit; if not, label not determinable.

## Manuscript edits
Only after the scoring outputs are saved, copy the identified current manuscript main.tex and make requested edits in the copy. Wrap each changed text region in `\\rev{...}` and record each change and line number in CHANGES.md. Do not alter existing manuscript/evidence files.
