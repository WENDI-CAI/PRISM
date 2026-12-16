# PRISM

**Universal crystal structure determination from powder diffraction via deep learning and a closed-loop agentic framework**

[Paper on arXiv](https://arxiv.org/abs/2612.11138)

Wendi Cai and Fanyang Mo  
Peking University

---

## Overview

**PRISM** is a unified crystal structure determination framework that solves zero-dimensional (0D) organic molecules, co-crystals, salts, metal complexes, inorganic lattices, 1D coordination polymers, and 2D/3D metal–organic and covalent organic frameworks directly from one-dimensional powder X-ray diffraction (PXRD) patterns across all seven crystal systems and all 230 space groups.

PRISM couples three components on an exact crystallographic symmetry manifold:
1. **Multimodal Symmetry & Wyckoff Predictor (`P-PXRD`, 57.54M)**: Fuses an edge-aware 2D chemical-graph encoder with 16D molecular-automorphism invariants, 128D explicit radial Patterson and Wilson diffraction descriptors, and a multiscale Fourier-Q spectral encoder (`PatternEncoder`) to rank all 230 space groups, unit-cell multiplicities $Z$, and International-Tables-admissible Wyckoff orbits.
2. **Symmetry-Manifold Rectified-Flow Generator (`G-PXRD`, 433.50M)**: Generates crystal structures directly within the symmetry-reduced asymmetric unit and crystal-system lattice subspace using a 12-layer Orbit-DiT backbone with real-time GPU forward diffraction feedback and directional reciprocal-axis Bragg combs at every ODE integration step.
3. **Verifiable Closed-Loop Agent**: Orchestrates six physical and neural tools—hypothesis compilation, de novo flow sampling, differentiable Pawley lattice anchoring, annealed torsional basin hopping, exact one-hop `gemmi` algebraic space-group rescue, and noise-gated Occam Rietveld refinement—under strictly isolated evaluation contracts (`unknown_sg`, `known_sg`, `fixed_lattice`, `true_symmetry`) without interatomic potentials.

## Repository Structure

```text
PRISM/
├── configs/                 # Clean model and simulation YAML configurations
├── prism/
│   ├── checkpoints.py       # Unified checkpoint loader (weights_only=True safe)
│   ├── core/                # Symmetry coordinates, lattice manifold, orbit algebra
│   ├── periodic/            # Crystallographic symmetry operations, Wyckoff sites, quotient topology
│   ├── manifold/            # Orbit-DiT backbone, rectified flow, stratified sampler
│   ├── models/              # Crystal-DiT attention blocks and Triton kernels
│   ├── postprocess/         # Stereochemical projection and declashing
│   ├── symmetry/            # P-PXRD and P-noPXRD architectures, datasets, and training
│   ├── simulation/          # Forward diffraction physics, PatternEncoder, Pawley/Rietveld refinement
│   ├── agent/               # Closed-loop controller, hypothesis compiler, diagnostics, policies, ranker
│   ├── evaluation/          # 2x2x2 supercell packing RMSD, geometry checks, cluster bootstrap & McNemar
│   └── baselines/           # Traditional direct-space comparators (FOX-PT, GALLOP-Pawley)
├── scripts/                 # CLI entrypoints for inference, COD-206 evaluation, and baselines
├── tests/                   # Unit test suite
└── data/cod206/             # Unseen experimental COD-206 benchmark (206 patterns, 128 DOI clusters)
```

## Installation

```bash
conda create -n prism python=3.11 -y
conda activate prism
pip install -r requirements.txt
pip install -e .
```

Verify installation:

```bash
pytest tests/
```

## Model Checkpoints

Download the four checkpoints from [Hugging Face](https://huggingface.co/cWendi/PRISM). They contain inference-only FP32 EMA weights and support `torch.load(..., weights_only=True)`.

| Model | Role | Architecture | Parameters |
| :--- | :--- | :--- | ---: |
| `P-PXRD` | Multimodal symmetry & Wyckoff predictor | `SymmetryWyckoffPredictor` | 57.54M |
| `P-noPXRD` | Chemistry-only symmetry predictor (ablation) | `ChemistryOnlySymmetryPredictor` | 57.81M |
| `G-PXRD` | Diffraction-guided manifold generator | `OrbitDiT` | 433.50M |
| `G-noPXRD` | Unconditioned manifold generator (ablation) | `UnconditionedOrbitDiT` | 382.02M |

From the repository root, download the models and verify the files before loading them.

```bash
python -m pip install huggingface_hub
hf download cWendi/PRISM --local-dir checkpoints
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

```python
from prism import load_symmetry_predictor, load_structure_generator

predictor = load_symmetry_predictor("checkpoints/P-PXRD/model.pt", device="cuda")
generator = load_structure_generator("checkpoints/G-PXRD/model.pt", device="cuda")
```

## Quick Start

### 1. Solve a Crystal Structure from a Powder Pattern

```bash
python scripts/solve_crystal.py   --predictor checkpoints/P-PXRD/model.pt   --generator checkpoints/G-PXRD/model.pt   --smiles "O=c1ccc2ccccc2o1"   --pattern data/cod206/spectra_xy/1546047.xy   --wavelength 1.5406   --regime high_budget   --budget 20480   --wall-budget 1800   --out outputs/cod_1546047
```

Supply `--known-sg <1..230>` to run in `known_sg` mode or `--enantiopure` to restrict transitions to the 65 Sohncke chiral space groups.

### 2. Run Traditional Direct-Space Baselines

```bash
python scripts/run_baselines.py   --method gallop_pawley   --data-dir data/cod206   --cod-id 1546047   --wall-budget 1800   --out outputs/baselines
```

## Data Availability

- **COD-206 Experimental Benchmark (`data/cod206/`)**: All 206 unseen experimental powder patterns, reference CIFs, standardized heavy-atom structures, and blind inputs are openly distributed under COD's public-domain terms.
- **Training Corpus**: Structures from the Cambridge Structural Database (CSD) were accessed under an academic licence held by Peking University and are not redistributed. Licensed users may retrieve CSD entries directly via the Cambridge Crystallographic Data Centre.

## License

This project is released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{cai2026prism,
  title   = {Universal crystal structure determination from powder diffraction via deep learning and a closed-loop agentic framework},
  author  = {Cai, Wendi and Mo, Fanyang},
  journal = {arXiv preprint arXiv:2612.11138},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.11138}
}
```
