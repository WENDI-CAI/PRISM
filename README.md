<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/hero-light.png">
    <img src="docs/hero-light.png" width="100%" alt="PRISM · Powder diffraction and crystal packing of coumarin">
  </picture>
</p>

<p align="center">
  <strong>Universal crystal structure determination from powder diffraction<br>via deep learning and a closed-loop agentic framework</strong>
</p>

<p align="center">Wendi Cai &nbsp;·&nbsp; Fanyang Mo &nbsp;—&nbsp; <em>Peking University</em></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11138"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/badges/paper-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/badges/paper-light.svg"><img src="docs/badges/paper-light.svg" height="28" alt="Paper · arXiv:2612.11138"></picture></a>
  <a href="https://huggingface.co/cWendi/PRISM"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/badges/models-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/badges/models-light.svg"><img src="docs/badges/models-light.svg" height="28" alt="Checkpoints · Hugging Face"></picture></a>
  <a href="https://github.com/WENDI-CAI/PRISM/tree/main/data/cod206"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/badges/dataset-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/badges/dataset-light.svg"><img src="docs/badges/dataset-light.svg" height="28" alt="Benchmark · COD-206"></picture></a>
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/badges/start-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/badges/start-light.svg"><img src="docs/badges/start-light.svg" height="28" alt="Quick Start"></picture></a>
  <a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/badges/license-dark.svg"><source media="(prefers-color-scheme: light)" srcset="docs/badges/license-light.svg"><img src="docs/badges/license-light.svg" height="28" alt="License · MIT"></picture></a>
</p>

**PRISM** turns a powder X-ray diffraction (PXRD) pattern and a chemical description into ranked 3D crystal structures. It covers all seven crystal systems and 230 space groups, from flexible 0D molecular crystals and metal complexes to inorganic solids and 1D–3D periodic networks.

**P-PXRD** predicts symmetry, **G-PXRD** generates structures under those constraints, and the **PRISM Agent** uses differences between simulated and measured patterns to revise symmetry, resample or refine candidates.

## Overview & Key Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/overview-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/overview-light.png">
    <img src="docs/overview-light.png" width="100%" alt="PRISM inference loop and COD-206 solve rates. Blind Top-1 reached 44.7% and the blind pool oracle reached 69.4%.">
  </picture>
</p>

A structure counts as solved when its packing RMSD is below 2 Å. **Top-1** scores the first-ranked structure. The **oracle** counts a success if any candidate in the pool meets the threshold.

| Evaluation | Findings |
| :--- | :--- |
| **COD-206** | On 206 unseen scans, blind PRISM achieved **44.7%** Top-1 and **69.4%** oracle. With known space group (SG), Top-1 peaked at **50.5%** (1,200 s) and finished at **48.5%** (1,800 s) with **74.3%** oracle. |
| **1,000 crystals** | Blind Top-1 with early stopping reached **53.7%** on simulated patterns. Mean time was **52.8 s** on 100 targets with one A800 GPU. Top-1 was **56.6%** with known SG and **69.3%** with full discrete symmetry. |
| **Confidence** | Ranking COD-206 predictions by the confidence margin across space groups yielded **100.0%** precision at 10% coverage (21/21) and **95.1%** at 20% (39/41). |
| **Scope** | **7/7** crystal systems and **230/230** space groups. COD-206 spans molecular crystals, inorganic solids, coordination polymers and extended frameworks. |

At **1,800 s** per pattern, blind PRISM solved 92 cases, **3.8×** as many as GALLOP-Pawley (24, 11.7%) and **7.1×** as many as FOX-PT (13, 6.3%). GALLOP-Pawley peaked at **13.1%** at 120 s.

## Quick Start

<a name="installation"></a>

### 1. Installation

```bash
git clone https://github.com/WENDI-CAI/PRISM.git
cd PRISM
conda create -n prism python=3.11 -y
conda activate prism
python -m pip install -r requirements.txt
python -m pip install -e . huggingface_hub
python -m pytest tests/
```

### 2. Model Checkpoints

Download the two diffraction-conditioned models used in the example from [Hugging Face](https://huggingface.co/cWendi/PRISM/tree/main).

```bash
hf download cWendi/PRISM --include "P-PXRD/*" "G-PXRD/*" --local-dir checkpoints
```

| Model | Task | Parameters |
| :--- | :--- | ---: |
| `P-PXRD` | Predict symmetry from chemistry and diffraction | 57.54 M |
| `G-PXRD` | Generate structures with diffraction feedback | 433.50 M |
| `P-noPXRD` | Predict symmetry from chemistry alone | 57.81 M |
| `G-noPXRD` | Generate structures without diffraction feedback | 382.02 M |

<details>
<summary>Download and verify all four checkpoints</summary>

The complete release includes the two ablation models, configuration files and a SHA-256 manifest. The checkpoints contain FP32 exponential moving average weights.

```bash
hf download cWendi/PRISM --local-dir checkpoints
(cd checkpoints && shasum -a 256 -c SHA256SUMS.txt)
```

On Linux, `sha256sum -c SHA256SUMS.txt` also works inside the checkpoints directory.

</details>

### 3. Solve an Experimental Powder Pattern

Try **coumarin** (C₉H₆O₂, [COD 1546047](data/cod206/spectra_xy/1546047.xy)) with its measured Cu Kα pattern (λ = 1.54056 Å). Both examples use only the scan, wavelength and molecular SMILES. The four-candidate CPU budget is a quick check of the pipeline. See the [paper](https://arxiv.org/pdf/2612.11138) for the benchmark protocol.

#### Command line

```bash
python scripts/solve_crystal.py \
  --predictor checkpoints/P-PXRD/model.pt \
  --generator checkpoints/G-PXRD/model.pt \
  --pattern data/cod206/spectra_xy/1546047.xy \
  --wavelength 1.54056 --smiles 'O=c1ccc2ccccc2o1' \
  --regime standard --budget 4 --top 4 --seed 0 --device cpu \
  --out outputs/1546047-cli
```

#### Python API

```python
import numpy as np
from prism import load_structure_generator, load_symmetry_predictor
from prism.agent.controller import PRISMResolutionAgent, SearchBudget
from prism.agent.hypotheses import Molecule
from prism.agent.policy import CalibratedDiffractionRanker, PRISMAdaptivePolicy
from prism.agent.runner import raw_xy_to_public_channels

xy = np.loadtxt("data/cod206/spectra_xy/1546047.xy")
obs = raw_xy_to_public_channels(xy[:, 0], xy[:, 1], wavelength=1.54056)

device = "cpu"
agent = PRISMResolutionAgent(
    flow=load_structure_generator("checkpoints/G-PXRD", device=device),
    predictor=load_symmetry_predictor("checkpoints/P-PXRD", device=device),
    device=device,
    policy=PRISMAdaptivePolicy(),
    confidence=CalibratedDiffractionRanker(),
    budget=SearchBudget.from_total_generations(4),
)
out = agent.resolve(
    molecules=[Molecule.from_smiles("O=c1ccc2ccccc2o1", stoich=1)],
    observation=obs,
    out_dir="outputs/1546047",
    seed=0,
)
print(len(out["ranked"]))
```

The CLI writes to `outputs/1546047-cli/` and the Python example writes to `outputs/1546047/`. Each directory contains the candidate structures in `cifs/`, their ranking and scores in `ranked.json`, and the agent’s decisions in `trace.json`.

## COD-206 Benchmark

[COD-206](data/cod206/README.md) pairs **206 experimental patterns** (87 synchrotron and 119 laboratory scans) with structures from the Crystallography Open Database. The entries form **128 publication clusters**. Deduplication against the PRISM training corpus found zero structural overlap.

For blind evaluation, supply only the measured patterns and chemical inputs. Reserve the reference structures for scoring.

| Resource | Path | Contents |
| :--- | :--- | :--- |
| Catalog | [`metadata/cod206_catalog.csv`](data/cod206/metadata/cod206_catalog.csv) | COD IDs, wavelengths, DOIs and scan metadata |
| Measurements | [`spectra_xy/`](data/cod206/spectra_xy/) | 2θ in degrees and measured intensity |
| Q grids | [`qgrid/`](data/cod206/qgrid/) | Raw and background-subtracted patterns |
| Blind inputs | [`inputs/cod206_blind_inputs.pkl.gz`](data/cod206/inputs/cod206_blind_inputs.pkl.gz) | Chemistry, stoichiometry and connectivity |
| Structures | [`structures_cif/`](data/cod206/structures_cif/) | Heavy-atom CIFs for packing RMSD evaluation |

## Codebase Overview

| Directory | Purpose |
| :--- | :--- |
| [`prism/symmetry/`](prism/symmetry/) | Encode chemical graphs and predict space groups and Wyckoff sites |
| [`prism/manifold/`](prism/manifold/) | Generate structures by rectified flow on symmetry-constrained coordinates |
| [`prism/simulation/`](prism/simulation/) | Encode powder patterns, simulate diffraction and refine structures |
| [`prism/agent/`](prism/agent/) | Plan the search, diagnose residuals and rank candidates |
| [`prism/evaluation/`](prism/evaluation/) | Measure packing RMSD, check geometry and run statistical tests |
| [`prism/baselines/`](prism/baselines/) | Run the FOX-PT and GALLOP-Pawley solvers |
| [`scripts/`](scripts/) | Command-line entry points, including [`solve_crystal.py`](scripts/solve_crystal.py) |
| [`configs/`](configs/) | YAML settings for prediction, generation and diffraction simulation |

## Citation

```bibtex
@article{cai2026prism,
  title   = {Universal crystal structure determination from powder diffraction
             via deep learning and a closed-loop agentic framework},
  author  = {Cai, Wendi and Mo, Fanyang},
  journal = {arXiv preprint arXiv:2612.11138},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.11138},
  url     = {https://arxiv.org/abs/2612.11138}
}
```

## License and data access

PRISM code is available under the [MIT License](LICENSE). The [COD-206 data](data/cod206/README.md) come from the public-domain Crystallography Open Database. The training corpus includes Cambridge Structural Database entries accessed under an academic license held by Peking University. Those entries are excluded from this release and are available to licensed users through the Cambridge Crystallographic Data Centre.
