# COD-206 Experimental Powder Diffraction Benchmark

The **COD-206** benchmark comprises **206 unseen experimental powder X-ray diffraction (PXRD) patterns** paired with experimentally determined crystal structures from the [Crystallography Open Database (COD)](https://www.crystallography.net/cod/) across **128 independent publication clusters** (126 unique DOIs plus 2 singletons). All 206 entries are strictly deduplicated against the PRISM training corpus with zero structural leakage.

## Benchmark Composition

- **Radiation sources**: 87 synchrotron, 119 laboratory diffractometer scans
- **Material classes**: 120 0D organic molecular crystals, 28 inorganic solids, 20 1D coordination polymers, 38 2D/3D frameworks
- **Resolution span**: Measured $Q_{\max} \in [2.18, 12.88]\,\text{\AA}^{-1}$ (median $5.41\,\text{\AA}^{-1}$)
- **License / Provenance**: All crystal structures and diffraction data originate from the public-domain Crystallography Open Database (CC0). Individual literature DOIs are recorded in `metadata/cod206_catalog.csv`. `structures_cif/` provides the standardized heavy-atom conventional reference CIFs used for packing-RMSD evaluation; original deposited full-atom CIFs are publicly retrievable by COD ID from `https://www.crystallography.net/cod/<COD_ID>.cif`.

## Directory Structure

```text
data/cod206/
├── README.md
├── SHA256SUMS.txt
├── metadata/
│   ├── cod206_catalog.csv               # Flat table of experimental & structural metadata (206 rows)
│   └── cod206_catalog.json              # Machine-readable catalog with summary statistics
├── spectra_xy/                          # 206 original experimental (2theta_deg, intensity) .xy patterns
├── structures_cif/                      # 206 standardized heavy-atom conventional reference .cif files
├── qgrid/
│   ├── cod206_qgrid_bg.npz              # Background-subtracted [206, 4, 8192] Q-grid tensors
│   ├── cod206_qgrid_raw.npz             # Raw [206, 4, 8192] Q-grid tensors
│   └── cod206_qgrid_index.json          # Row-index mapping to COD identifiers
└── inputs/
    ├── cod206_blind_inputs.pkl.gz       # Strictly blind 2D/stoichiometric/periodic-quotient inputs
    └── cod206_reference_records.pkl.gz  # Standardized heavy-atom reference records for packing RMSD
```

## Quick Loading Example

```python
import csv, gzip, json, pickle
import numpy as np

with open("data/cod206/metadata/cod206_catalog.csv") as f:
    catalog = list(csv.DictReader(f))

qgrid = np.load("data/cod206/qgrid/cod206_qgrid_bg.npz")
channels = qgrid["channels"]  # shape: (206, 4, 8192), float32

with gzip.open("data/cod206/inputs/cod206_blind_inputs.pkl.gz", "rb") as f:
    blind_inputs = pickle.load(f)
```
