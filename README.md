<p align="center">
  <img src="docs/prism.png" width="100%" alt="PRISM — Crystal structure determination from powder diffraction. Experimental powder pattern and reference structure of coumarin, COD 1546047.">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11138"><img src="docs/paper.svg" height="35" alt="arXiv  ·  Paper"/></a> &nbsp;
  <a href="https://huggingface.co/cWendi/PRISM"><img src="docs/models.svg" height="35" alt="Hugging Face"/></a> &nbsp;
  <a href="https://github.com/WENDI-CAI/PRISM/tree/main/data/cod206"><img src="docs/dataset.svg" height="35" alt="COD-206"/></a> &nbsp;
  <a href="#quick-start"><img src="docs/start.svg" height="35" alt="Quick start"/></a>
</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.11138">Universal crystal structure determination from powder diffraction<br>via deep learning and a closed-loop agentic framework</a>
</h3>
<p align="center">Wendi Cai &nbsp;·&nbsp; Fanyang Mo<br><em>Peking University</em></p>
**PRISM** takes a powder X-ray diffraction (PXRD) pattern and a chemical description, then returns ranked three-dimensional crystal structures. It covers molecular crystals, inorganic solids and extended networks across all seven crystal systems and 230 space groups.

The symmetry predictor ranks space groups and Wyckoff positions. A flow-matching generator builds candidates under those symmetry constraints. The agent compares each candidate’s simulated diffraction pattern with the measurement, then revises the symmetry, samples new conformations or refines the structure.

## Quick start

### Installation

```bash
git clone https://github.com/WENDI-CAI/PRISM.git
cd PRISM
conda create -n prism python=3.11 -y
conda activate prism
python -m pip install -r requirements.txt
python -m pip install -e . huggingface_hub
python -m pytest tests/
```

### Model checkpoints

The weights are pending upload. Once available, download the two diffraction-conditioned models used in the example from [Hugging Face](https://huggingface.co/cWendi/PRISM/tree/main).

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

### Solve a powder pattern

Try **coumarin** ([COD 1546047](data/cod206/spectra_xy/1546047.xy)), the example in the banner. This small CPU run generates four candidates from the measured pattern and molecular SMILES. It uses no known space group or reference coordinates.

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

Open `outputs/1546047/cifs/` for the candidate structures and `ranked.json` for their scores. The agent also writes its decisions to `trace.json`. This example checks the inference pipeline with a small search budget. See the [paper](https://arxiv.org/pdf/2612.11138) for the full experimental protocol.

## COD-206 benchmark

The [benchmark](data/cod206/) contains 206 experimental powder patterns from the Crystallography Open Database, grouped into 128 publication clusters. For blind evaluation, use the measured patterns and chemical inputs. Reserve reference structures for scoring.

| Resource | Contents |
| :--- | :--- |
| [Catalog](data/cod206/metadata/cod206_catalog.csv) | Sample IDs, wavelengths, literature DOIs and measurement metadata |
| [Experimental scans](data/cod206/spectra_xy/) | Two-column files with 2θ in degrees and measured intensity |
| [Q grids](data/cod206/qgrid/) | Raw and background-subtracted patterns on a common grid |
| [Blind inputs](data/cod206/inputs/cod206_blind_inputs.pkl.gz) | Chemical and connectivity information |
| [Reference structures](data/cod206/structures_cif/) | Heavy-atom CIFs for packing RMSD evaluation |

<details>
<summary>Explore the implementation</summary>

- [Symmetry prediction](prism/symmetry/) covers chemical graph encoding, space groups and Wyckoff sites.
- [Structure generation](prism/manifold/) implements rectified flow on symmetry-constrained coordinates.
- [Diffraction simulation](prism/simulation/) includes the pattern encoder, forward models and refinement.
- [Agent](prism/agent/) manages candidate generation, diagnosis and ranking.
- [Evaluation](prism/evaluation/) provides packing RMSD, geometry checks and statistical tests.
- [Baselines](prism/baselines/) contains the FOX-PT and GALLOP-Pawley implementations.

</details>

## Citation

```bibtex
@article{cai2026prism,
  title   = {Universal crystal structure determination from powder diffraction via deep learning and a closed-loop agentic framework},
  author  = {Cai, Wendi and Mo, Fanyang},
  journal = {arXiv preprint arXiv:2612.11138},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.11138},
  url     = {https://arxiv.org/abs/2612.11138}
}
```

## License and data access

PRISM code is available under the [MIT License](LICENSE). The [COD-206 data](data/cod206/README.md) come from the public-domain Crystallography Open Database. The training corpus includes Cambridge Structural Database entries accessed under an academic license held by Peking University. Those entries are excluded from this release and are available to licensed users through the Cambridge Crystallographic Data Centre.
