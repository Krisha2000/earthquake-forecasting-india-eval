# Later-period ComCat CSV provenance

The supplied download was named `6_jan_25_to_26_10_26.csv`; an archived byte-identical copy is named `USGS_APPEND.csv`. SHA-256 of both files: `a8bcec88f6929b5c8205795155f29d1d591d8f6c955cc45c38cba888acc4282e`. This hash agrees with the extension manifest. The CSV itself is not redistributed in this candidate.

Observed values in the **1,298 CSV rows**, before filtering:

| Field | Observed minimum | Observed maximum | Missing |
|---|---:|---:|---:|
| UTC event time | 2025-01-06T04:32:36.837Z | 2026-10-25T22:01:35.793Z | 0 |
| Latitude (degrees) | 6.0835 | 38.9688 | 0 |
| Longitude (degrees) | 68.0010 | 97.9069 | 0 |
| Magnitude | 3.4 | 7.7 | 0 |

The file has 1,295 `earthquake` and three `landslide` records. These are **observed extrema in the returned rows, not the original query limits**. The exact search parameters, request URL, acquisition response and retrieval metadata were not supplied; do not reconstruct or claim an exact HTTP query from these numbers. The records may have been updated in ComCat since the export. The publication analysis excludes the landslides and handles event-ID overlaps separately; the observed extrema above refer to the supplied file before those operations.

USGS ComCat search and API documentation: https://earthquake.usgs.gov/fdsnws/event/1/ . Geological Survey of India BHUKOSH gateway listing: https://ap.data.gov.in/catalog/bhukosh . Consult the relevant data provider for present access and terms.
