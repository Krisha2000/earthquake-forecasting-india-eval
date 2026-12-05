# Data and software availability — candidate, not a public release

**Author confirmation required:** repository URL, archival DOI, author permissions, selected code license, rights to source snapshots, forecast arrays, input data, figures, and third-party dependencies. Zenodo DOI: **[DOI to be assigned after approved deposit]**. License: **[authors to select and confirm; no open-source license asserted]**.

USGS ComCat event data can be obtained through https://earthquake.usgs.gov/fdsnws/event/1/ (CSV format and supported event, time, location and magnitude filters are documented there). An independently retrieved current catalogue is not guaranteed to reproduce the original export, since catalog records can be revised. See DATA_PROVENANCE_NOTE.md for the observed extrema, exact supplied-file hash, and the missing acquisition metadata.

BHUKOSH is the Geological Survey of India geoscience-data gateway: https://ap.data.gov.in/catalog/bhukosh . Obtain geology and fault layers through the provider and check the license and redistribution terms of the exact layers and versions used. This listing does not by itself establish rights to redistribute every derived layer.

Raw BHUKOSH layers are excluded pending item-specific permissions. Trained checkpoints, the large preprocessed historical feature/map caches, full raw catalogues, and prediction arrays are excluded pending author approval, due to size, source permissions, and unresolved release/provenance decisions. **This exclusion prevents independent regeneration of all model forecasts, all probability scores, and all bootstrap replicates from this candidate alone.** Small aggregate summaries are included for review; they do not establish end-to-end reproducibility.

Full training/inference additionally requires the exact historical catalogue and map derivatives, normalized inputs, split definitions, dependencies, model weights for inference, and suitable GPU infrastructure. Merely downloading current ComCat and BHUKOSH data is not sufficient to recreate the historical cache or authenticate its normalization lineage.
