"""Pinned crystal-core identity and legacy checkpoint compatibility checks."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

LEGACY_CORE_VERSION = "prism-legacy"
CORE_VERSION = "prism-core"
GENERATOR_CORE_VERSION = "prism-fullcell"
PERIODIC_GENERATOR_CORE_VERSION = "prism-periodic-core"
STANDARD_DIT_CORE_VERSION = "prism-orbit-dit"
SALA1_GENERATOR_UPSTREAM_COMMIT = "57f171f62a472e3a93b5b2cea29acdfd5ed91fc5"
LATTICE_SETTING_VERSION = "public-metric-chart-v1"
GENERATOR_UPSTREAM_COMMIT = "a122f096415ddf9bc03d70361b82fc6716d87e11"
CHEMISTRY_UPSTREAM_COMMIT = "4a85fef06a12fac1c24afba29a3bdd6633689dbd"
LOSS_UPSTREAM_COMMIT = "97e801865e17ee1766005568b2ee0ba922e633ac"
UPSTREAM_COMMIT = "e7b21d40bbf5f377cc0ffc60438f54d615aed921"
ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = ROOT / "sala"


def ensure_bundled_core() -> None:
    """Fail rather than combine an external SALA installation with this core."""
    spec = importlib.util.find_spec("sala")
    origin = Path(spec.origin).resolve() if spec and spec.origin else None
    if origin is None or not origin.is_relative_to(CORE_ROOT):
        raise ImportError(
            f"PXRD requires its pinned crystal core at {CORE_ROOT}; "
            f"resolved sala to {origin}. Put {ROOT} first on PYTHONPATH."
        )
    for name, module in tuple(sys.modules.items()):
        if name == "sala" or name.startswith("sala."):
            filename = getattr(module, "__file__", None)
            if filename and not Path(filename).resolve().is_relative_to(CORE_ROOT):
                raise ImportError(f"Mixed SALA core detected: {name} was loaded from {filename}")


def coordinate_loss_contract(config: dict) -> tuple[str, float]:
    """Resolve explicit loss semantics, including historical missing fields."""
    flow = config.get("flow", {})
    mode = flow.get("coordinate_loss", "orbit_velocity")
    if mode not in {"orbit_velocity", "fullcell_orbit_velocity", "fullcell_clean_velocity", "supercell_clean_endpoint"}:
        raise ValueError("unsupported coordinate_loss")
    if mode == "fullcell_clean_velocity" and flow.get("prediction_type", "velocity") != "x":
        raise ValueError("fullcell_clean_velocity requires x prediction")
    if mode == "fullcell_orbit_velocity" and flow.get("prediction_type", "velocity") != "velocity":
        raise ValueError("fullcell_orbit_velocity requires velocity prediction")
    if mode == "supercell_clean_endpoint":
        if (flow.get("flow_design") != "manifold_velocity"
                or flow.get("endpoint_objective") != "supercell_endpoint"
                or flow.get("prediction_type", "velocity") != "velocity"
                or flow.get("coordinate_loss_lattice") != "predicted_clean"):
            raise ValueError("supercell_clean_endpoint requires its PRISM predicted-clean velocity operator")
        if flow.get("full_cell_endpoint_weight", 0.0) != 0.0:
            raise ValueError("supercell_clean_endpoint forbids an additional full-cell endpoint objective")
    metric = flow.get("coordinate_loss_lattice", "current")
    if metric not in {"current", "predicted_clean"}:
        raise ValueError("coordinate_loss_lattice must be current or predicted_clean")
    if metric == "predicted_clean" and mode not in {"fullcell_orbit_velocity", "supercell_clean_endpoint"}:
        raise ValueError("predicted_clean lattice metric requires fullcell_orbit_velocity or supercell_clean_endpoint")
    scale = flow.get("coord_scale", 8.0)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("coord_scale must be finite and positive")
    weight = flow.get("coordinate_loss_weight")
    if weight is None:
        weight = scale ** -2 if mode in {"fullcell_clean_velocity", "fullcell_orbit_velocity"} else 1.0
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("coordinate_loss_weight must be finite and nonnegative")
    return mode, float(weight)



def validate_lattice_setting_prior(config: dict, table: dict) -> None:
    """A fitted prior is meaningful only in its declared lattice coordinates."""
    expected = LATTICE_SETTING_VERSION if config.get("core_version") == GENERATOR_CORE_VERSION else None
    actual = table.get("fit", {}).get("lattice_setting_version")
    if actual != expected:
        raise ValueError(
            f"Lattice prior coordinate setting differs from this core: "
            f"expected {expected!r}, found {actual!r}; use a prior fitted with the matching codec"
        )


def observation_bank_contract(config: dict):
    """Checkpoint-level identity; no filesystem reads or bank tensors here."""
    manifest = config.get("observation_bank_manifest", "")
    digest = config.get("observation_bank_sha256", "")
    seed = config.get("observation_bank_seed", 0)
    protocol = config.get("observation_bank_seed_protocol", "")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("observation_bank_seed must be a nonnegative integer")
    if not manifest:
        if digest or protocol or seed:
            raise ValueError("observation bank identity/seed requires observation_bank_manifest")
        return None
    from prism.simulation.contracts import SIMULATION_VERSION
    if not isinstance(manifest, str) or config.get("simulation_version") != SIMULATION_VERSION:
        raise ValueError("observation banks require an explicit simulation and manifest path")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("observation_bank_sha256 must pin a completed bank manifest")
    from prism.simulation.observation_bank import SELECTION_SEED_PROTOCOL
    if protocol != SELECTION_SEED_PROTOCOL:
        raise ValueError("observation bank selection seed protocol must be explicit and supported")
    return digest, seed, protocol


def model_conditions_contract(config: dict):
    """Pin derived model conditions independently of immutable observation records."""
    path = config.get("model_conditions_receipt", "")
    digest = config.get("model_conditions_sha256", "")
    if not path:
        if digest:
            raise ValueError("model_conditions_sha256 requires model_conditions_receipt")
        return None
    if not isinstance(path, str) or not isinstance(digest, str) or len(digest) != 64 or any(
        c not in "0123456789abcdef" for c in digest
    ):
        raise ValueError("model conditions require a receipt and SHA256")
    return digest


def validate_checkpoint_config(config: dict) -> str:
    """Accept historical velocity recipes or this explicitly versioned core."""
    ensure_bundled_core()
    simulation = validate_simulation_config(config)
    observation_bank_contract(config)
    conditions = model_conditions_contract(config)
    version = config.get("core_version")
    if simulation != "pxrd-simulation-v1" and version not in (CORE_VERSION, LEGACY_CORE_VERSION, GENERATOR_CORE_VERSION, PERIODIC_GENERATOR_CORE_VERSION, STANDARD_DIT_CORE_VERSION):
        raise ValueError(" requires an explicit pinned core_version")
    if version not in (None, CORE_VERSION, LEGACY_CORE_VERSION, GENERATOR_CORE_VERSION, PERIODIC_GENERATOR_CORE_VERSION, STANDARD_DIT_CORE_VERSION):
        raise ValueError(f"Unsupported PXRD core_version {version!r}; expected {CORE_VERSION!r}")
    if config.get("model", {}).get("architecture") == "fullcell_jit_mic" and version != GENERATOR_CORE_VERSION:
        raise ValueError("fullcell_jit_mic requires the explicit generator core version; legacy generator checkpoints are incompatible")
    if conditions is not None and version not in (PERIODIC_GENERATOR_CORE_VERSION, STANDARD_DIT_CORE_VERSION):
        raise ValueError("model condition overlays require the new PRISM or Standard-DiT generator core; start a fresh run")
    architecture = config.get("model", {}).get("architecture")
    if architecture == "manifold_periodic" and version != PERIODIC_GENERATOR_CORE_VERSION:
        raise ValueError("manifold_periodic requires the explicit PRISM generator core; start a fresh run")
    if architecture == "standard_orbit_dit" and version != STANDARD_DIT_CORE_VERSION:
        raise ValueError("standard_orbit_dit requires STANDARD_DIT_CORE_VERSION; start a fresh run")
    if config.get("flow", {}).get("flow_design") == "manifold_velocity" and version not in (PERIODIC_GENERATOR_CORE_VERSION, STANDARD_DIT_CORE_VERSION):
        raise ValueError("PRISM flow requires the explicit PRISM or Standard-DiT generator core; start a fresh run")
    if version == PERIODIC_GENERATOR_CORE_VERSION:
        model, flow = config.get("model", {}), config.get("flow", {})
        required_model = {
            "architecture": "manifold_periodic", "input_contract": "complete_identity_v1",
            "periodic_representation": "partner_ports", "backbone": "dit",
            "prediction_type": "velocity",
        }
        required_flow = {
            "flow_design": "manifold_velocity", "endpoint_objective": "supercell_endpoint",
            "coordinate_loss": "supercell_clean_endpoint", "coordinate_loss_lattice": "predicted_clean",
            "lattice_prior_type": "volume_prior", "lattice_decode_mode": "manifold",
            "prediction_type": "velocity",
        }
        changed = [f"model.{key}" for key, value in required_model.items() if model.get(key) != value]
        changed += [f"flow.{key}" for key, value in required_flow.items() if flow.get(key) != value]
        if changed:
            raise ValueError("PRISM generator contract mismatch: " + ", ".join(changed))
        if conditions is None:
            raise ValueError("PRISM generator requires a verified model_conditions_receipt")
        if (config.get("lattice_prior_path") or flow.get("lattice_prior_table")
                or flow.get("lattice_prior_sha256") or flow.get("volume_per_atom")):
            raise ValueError("PRISM analytic prior forbids fitted prior assets/category tables")
    if version == STANDARD_DIT_CORE_VERSION:
        model, flow = config.get("model", {}), config.get("flow", {})
        required_model = {
            "architecture": "standard_orbit_dit",
            "input_contract": "deterministic_chemistry",
            "periodic_representation": "partner_ports",
            "backbone": "dit",
            "prediction_type": "velocity",
            "pair_bias": False,
            "chemical_features": True,
        }
        required_flow = {
            "flow_design": "manifold_velocity",
            "endpoint_objective": "supercell_endpoint",
            "coordinate_loss": "supercell_clean_endpoint",
            "coordinate_loss_lattice": "predicted_clean",
            "lattice_prior_type": "volume_prior",
            "lattice_decode_mode": "manifold",
            "prediction_type": "velocity",
        }
        changed = [f"model.{key}" for key, value in required_model.items() if model.get(key) != value]
        changed += [f"flow.{key}" for key, value in required_flow.items() if flow.get(key) != value]
        if changed:
            raise ValueError("Standard-DiT generator contract mismatch: " + ", ".join(changed))
        if conditions is None:
            raise ValueError("Standard-DiT generator requires a verified model_conditions_receipt")
    if config.get("flow", {}).get("lattice_prior_table"):
        validate_lattice_setting_prior(config, config["flow"]["lattice_prior_table"])
    coordinate_objective = coordinate_loss_contract(config)
    model, flow = config.get("model", {}), config.get("flow", {})
    mp, fp = model.get("prediction_type", "velocity"), flow.get("prediction_type", "velocity")
    if mp != fp:
        raise ValueError("model and flow prediction_type must agree")
    if version is None:
        legacy_model = {
            "backbone": "dit", "prediction_type": "velocity",
            "chemical_features": False, "compute_geometry_mode": "legacy",
        }
        legacy_flow = {
            "prediction_type": "velocity", "coordinate_loss": "orbit_velocity",
            "lattice_prior_type": "legacy_volume",
            "lattice_decode_mode": "legacy_clip", "compute_geometry_mode": "legacy",
        }
        changed = [f"model.{key}" for key, value in legacy_model.items() if model.get(key, value) != value]
        changed += [f"flow.{key}" for key, value in legacy_flow.items() if flow.get(key, value) != value]
        if coordinate_objective[1] != 1.0:
            changed.append("flow.coordinate_loss_weight")
        if changed:
            raise ValueError(
                "Unversioned checkpoints/configs are legacy velocity recipes. "
                f"Set core_version={CORE_VERSION!r} for a new run; changed: {', '.join(changed)}"
            )
        return "legacy-76e4bce"
    return version


def q_adapter_contract() -> dict:
    """The complete model-visible input semantics, saved with every checkpoint."""
    from prism.simulation.contracts import Q_ADAPTER_VERSION, Q_MIN, Q_MAX, N_BINS
    return {
        "version": Q_ADAPTER_VERSION,
        "q_min": Q_MIN, "q_max": Q_MAX, "n_bins": N_BINS,
        "n_tokens": 256, "channels": 7, "token_stride": 32,
        "position_encoding": "physical-q-fourier-multiscale",
        "intensity_transform": "asinh-public-robustscale",
        "feedback_transform": "asinh-periodic-per-mass",
    }


def validate_simulation_config(config: dict) -> str:
    """Reject changed grid/channel meaning even when tensor shapes happen to match."""
    from prism.simulation.contracts import SIMULATION_VERSION
    version, adapter = config.get("simulation_version"), config.get("q_adapter")
    if version is None:
        if adapter is not None:
            raise ValueError("q_adapter requires an explicit simulation_version")
        return "pxrd-simulation-v1"
    if version != SIMULATION_VERSION:
        raise ValueError(f"unsupported simulation_version {version!r}")
    expected = q_adapter_contract()
    if adapter != expected:
        raise ValueError(f" q_adapter semantics must match the frozen contract: {expected!r}")
    return version


def validate_simulation_resume(saved: dict, current: dict) -> None:
    """ weights may initialize an explicitly migrated model, never resume ."""
    old = validate_simulation_config(saved)
    new = validate_simulation_config(current)
    if old != new or saved.get("q_adapter") != current.get("q_adapter"):
        raise ValueError("simulation_version/q_adapter mismatch: and cannot resume each other")
    if model_conditions_contract(saved) != model_conditions_contract(current):
        raise ValueError("model condition receipt changed; use a new run")
    if observation_bank_contract(saved) != observation_bank_contract(current):
        raise ValueError("observation bank manifest/selection seed protocol changed; use a new run")
