# Earthquake forecasting: analysis-only release candidate

**Candidate for author and rights review; not a public deposit.** Zenodo DOI: **[to be assigned]**. The analysis is retrospective. The candidate contains selected aggregate saved results; it does not include the raw forecast arrays needed for a complete rerun. In particular, there is currently no verified Zenodo saved-arrays bundle.

## License

The original code in `code/` is offered under the MIT license in [LICENSE](LICENSE). The authors intend to release their own `saved_results/` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); copyright ownership and redistribution permissions must be confirmed before publication. These terms do not override any third-party rights, including those associated with external geospatial layers or source-derived code. `SOURCE_HASHES.tsv` records earlier source and sanitized-copy hashes; subsequently edited scripts have changed and must not be checked against its sanitized-copy column.

Git cannot ignore binary files conditionally by size through `.gitignore`, so all `.h5`, `.npz`, and `.npy` files are ignored, even those under 50 MB.

## A. Review included saved results and regenerate figures

Use Python with NumPy, Matplotlib and scikit-learn. The environment recipe is a candidate, not an independently validated lock. From the release root:

```sh
python code/figures/verify_saved_summaries.py
python code/figures/generate_all.py --output /tmp/test_figs
```

Use `--overwrite-figures` only to replace figures already in that output directory. `main_figures.py`, `supplement_figures.py` and `array_figures.py` can also be run directly; set `UNIFIED_FIGURE_OUTPUT=/tmp/test_figs` to select their output directory. They generate ten figure pairs from summaries: 01–05, 07, 11–14. Two figures are explicitly skipped: figure 10 needs the original test-label array and boundary geometry; figure 16 needs the individual extension forecast and baseline arrays and labels. Their inputs cannot be recovered from aggregate scores. A successful summary check verifies selected arithmetic, not independent bootstrap replication. Full tables and intervals cannot all be recomputed using only this candidate.

## Optional saved-arrays bundle and commands

No bundle has yet been deposited; the following is a **required proposed layout**, not a claim about an existing Zenodo download. With all relevant files placed under `data_bundle/`, the portable scoring commands are:

```sh
python code/reference_analysis/analyze_saved_results.py --bundle data_bundle --output /tmp/four_class_scores.json
python code/reference_analysis/evaluate_historical_rate_baseline.py --bundle data_bundle --output /tmp/climatology.json
mkdir -p /tmp/bootstrap_results
python code/reference_analysis/rescore_bootstrap.py --bundle data_bundle --output-dir /tmp/bootstrap_results
```

Outputs must not already exist. Inputs are read only. These commands need the following paths (all under `data_bundle/`):

```text
four_class/
  labels.npy                              # (1468, 110), original four-class test labels
  predictions/{E0,E1,E2,E3,SA,ST}/seed_{42,101,202,303,404}.npy # each (1468,110,4)
annual_global_overlay_20261013T115331Z/
  origins.npy
  labels.npy                              # four-class labels aligned with origins
etas_daily_test_20261021T022433Z/LABELS.npy  # (1468,110), three-class test labels
new_forecast_extension_20261026T201300Z_execution/
  origins_utc.npy
  labels_three_class.npy
  etas_spatial_background_tuning_20261030T100100Z/test_probabilities_selected_scale.npy
  final_release_20261027T020800Z/
    predictions_3class_E0_E3/{E2,E3}_seed_{42,101,202,303,404}_probabilities.npy
    baselines_taskC/{cell_climatology_test,smoothed_seismicity_test}.npy
    etas_extension_frozen_500_v2/probabilities.npy
    etas_temperature_calibration_20261027T002100Z/temperature_scaled_probabilities.npy
taskD_cpu_extension_20261028T093000Z/
  {E2,E3}_seed_{505,606,707,808,909}/extension_probabilities.npy
```

Braced names denote every combination, not literal filenames. Extension probability arrays have shape `(657,110,3)`. The four-class script computes classifications and probability summaries from 30 arrays; it does not reproduce the original protected-file audit or all historical outputs. The bootstrap script recreates its 2,000-replicate calculations and may take considerable time. Because the actual bundle is absent, these commands have **not** been verified end-to-end against the study arrays; their expected layout and hashes need validation before deposit. Figure 10/16 generation from an optional bundle is not yet implemented.

## B. Full model training and inference

Training and saved-model inference require additional USGS ComCat and BHUKOSH/GSI inputs, derived caches, a fully specified compatible runtime, GPU resources and, for inference, checkpoints. Raw BHUKOSH layers, caches and checkpoints are excluded. See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) and [DATA_PROVENANCE_NOTE.md](DATA_PROVENANCE_NOTE.md). This candidate is not a complete independently verified training pipeline, and the container recipe is not the original locked image.
