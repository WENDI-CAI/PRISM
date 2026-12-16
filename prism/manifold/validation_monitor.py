"""Joint endpoint validation selection for structure-weighted training.

This conservative guard avoids silently exchanging lattice error for coordinate
error. It is a training monitor, not a substitute for the frozen physical eval.
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import asdict

import torch


def has_clean_state_metrics(flow_config: dict) -> bool:
    """Whether the configured flow emits the endpoint monitor diagnostics."""
    prediction = flow_config.get("prediction_type", "velocity")
    if flow_config.get("endpoint_objective") == "supercell_endpoint":
        return (flow_config.get("flow_design") == "manifold_velocity" and prediction == "velocity"
                and flow_config.get("coordinate_loss") == "supercell_clean_endpoint")
    return prediction == "x" or (
        prediction == "velocity"
        and flow_config.get("coordinate_loss") == "fullcell_orbit_velocity"
    )


class JointValidationMonitor:
    METRICS = {"coord": "ema/loss_x_w", "lattice": "ema/loss_x_z"}
    VERSION = "clean-state-joint-v1"

    def __init__(self, cfg, *, rank: int, state: dict | None = None):
        self.cfg, self.rank = cfg, rank
 # Per-instance keys prevent a new monitor from changing legacy policies.
        self.METRICS = dict(type(self).METRICS)
        self.enabled = bool(cfg.save_best_validation or cfg.early_stopping_patience)
        self.policy = {
            "version": self.VERSION, "metrics": self.METRICS,
            "relative_min_delta": cfg.validation_min_delta,
            "patience": cfg.early_stopping_patience,
            "min_steps": cfg.early_stopping_min_steps,
            "weights": "ema",
        }
        if (cfg.flow.get("prediction_type", "velocity") == "velocity"
                and cfg.flow.get("coordinate_loss") == "fullcell_orbit_velocity"):
 # The keys stay stable, but the new coordinate metric is an inferred
 # state endpoint in the input-lattice gauge, not decoded clean xyz.
            self.policy.update(
                version="orbit-velocity-endpoint-joint-v1",
                coordinate_space="normalized-orbit/input-lattice-gauge",
                coordinate_normalizer="sum(multiplicity*dof)",
                endpoint_time_weight="per-structure t^2",
            )
            if cfg.flow.get("coordinate_loss_lattice", "current") == "predicted_clean":
 # The input-lattice fractional tangent is measured in Lhat_0.
 # This is a changed metric, not a decoded Cartesian endpoint.
                self.policy.update(
                    version="predicted-cell-orbit-velocity-endpoint-joint-v1",
                    coordinate_space="input-lattice-fractional-tangent/predicted-clean-cell",
                    coordinate_metric="C(L_t) L_t^-1 Lhat_0",
                )
        if cfg.flow.get("flow_design", "prism") == "manifold_velocity":
 # Keep this project's conservative stopping schedule and proxy keys;
 # actual input-cell endpoint loss is logged separately, not relabeled.
            self.policy.update(
                version="manifold_velocity-fullcell-velocity-proxy-joint-v1",
                coordinate_space="normalized-fullcell-velocity/current-lattice",
                coordinate_normalizer="3N",
                coordinate_gauge="none",
                endpoint_time_weight="per-structure t^2",
                actual_endpoint_metric="ema/loss_full_cell_endpoint",
            )
            if cfg.flow.get("endpoint_objective", "legacy") == "clean_geometry_v1":
 # Retain the conservative velocity-proxy selection rule while
 # recording the changed normalization and actual clean geometry.
 # The versioned policy rejects old monitor state on resume.
                self.policy.update(
                    version="manifold_velocity-clean-geometry-proxy-joint-v1",
                    flow_objective="clean_geometry_v1",
                    coordinate_normalizer="sum(multiplicity*dof)",
                    actual_endpoint_space="clean-cartesian/predicted-lattice-vs-reference-lattice",
                    actual_endpoint_normalizer="3N*coord_scale^2",
                    contact_geometry="matched-port-images/clean-lattices",
                )
        if cfg.flow.get("endpoint_objective") == "supercell_endpoint":
            if not has_clean_state_metrics(cfg.flow):
                raise ValueError("supercell endpoint monitoring requires its matching PRISM velocity recipe")
            self.METRICS = {"coord": "ema/loss_supercell_endpoint", "lattice": "ema/loss_lattice_endpoint"}
            self.policy.update(
                version="manifold_velocity-supercell-clean-endpoint-joint-v1", metrics=self.METRICS,
                flow_objective="supercell_endpoint",
                coordinate_space="clean-cartesian-2x2x2/predicted-vs-reference-lattice",
                coordinate_normalizer="3*8*N*coord_scale^2", coordinate_gauge="none",
                supercell_images="{0,1}^3; matched indices and origin",
                endpoint_time_weight="none; actual clean endpoints",
                actual_endpoint_metric="ema/loss_supercell_endpoint",
                lattice_space="standardized-clean-z", lattice_normalizer="active lattice DOF",
                output_pullback_lattice="predicted clean Lhat_0",
                contact_geometry="matched-port-images/clean-lattices",
            )
        self.state = {
            "policy": self.policy, "best": {}, "joint": None,
            "bad_checks": 0, "checks": 0, "last_step": None, "stopped": False,
        }
        if state and self.enabled:
            if state.get("policy") != self.policy:
                raise ValueError("validation-monitor policy changed on resume")
            self.state = copy.deepcopy(state)

    @property
    def stopped(self) -> bool:
        return self.enabled and bool(self.state["stopped"])

    def state_dict(self) -> dict | None:
        return copy.deepcopy(self.state) if self.enabled else None

    def _improves(self, value: float, previous: float) -> bool:
        return value < previous and previous - value >= self.cfg.validation_min_delta * max(abs(previous), 1e-12)

    def _save(self, label: str, raw_model, ema, step: int, metrics: dict) -> None:
        if self.rank != 0 or not self.cfg.save_best_validation:
            return
 # Fixed filenames bound storage; each artifact contains its full recipe,
 # selection rule, step and metrics and is atomically replaced. Paired
 # raw/EMA tensors support the frozen standard evaluator; optimizer
 # and NumPy RNG state belong only in the resumable last checkpoint.
        path = os.path.join(self.cfg.out_dir, f"best_{label}.pt")
        torch.save({
            "model": raw_model.state_dict(), "ema": ema.state_dict(),
            "step": step, "config": asdict(self.cfg),
            "validation": metrics, "selection": label,
            "validation_monitor": self.state_dict(),
        }, path + ".tmp")
        os.replace(path + ".tmp", path)

    def observe(self, metrics: dict, step: int, raw_model, ema) -> bool:
        if not self.enabled:
            return False
        if any(key not in metrics for key in self.METRICS.values()):
            raise ValueError("joint validation monitoring is missing clean-state metrics")
        values = {name: float(metrics[key]) for name, key in self.METRICS.items()}
        valid = all(math.isfinite(value) and value >= 0 for value in values.values())
        self.state["checks"] += 1
        self.state["last_step"] = step
        saves = []
        accepted = False
        if valid:
            for name, value in values.items():
                prior = self.state["best"].get(name)
                if prior is None or self._improves(value, prior["value"]):
                    self.state["best"][name] = {"value": value, "step": step}
                    saves.append(name)
            joint = self.state["joint"]
            if joint is None:
                accepted = True
            else:
                previous = joint["values"]
 # Only numerical tolerance, never a hidden tradeoff allowance.
                nonworse = all(value <= previous[name] + 1e-12 * max(1.0, abs(previous[name]))
                               for name, value in values.items())
                accepted = nonworse and any(self._improves(value, previous[name])
                                            for name, value in values.items())
            if accepted:
                self.state["joint"] = {"values": values, "step": step}
                saves.append("joint")
        if accepted:
            self.state["bad_checks"] = 0
        elif step >= self.cfg.early_stopping_min_steps:
            self.state["bad_checks"] += 1
        self.state["stopped"] = bool(
            self.cfg.early_stopping_patience
            and step >= self.cfg.early_stopping_min_steps
            and self.state["bad_checks"] >= self.cfg.early_stopping_patience
        )
        for name in saves:
            self._save(name, raw_model, ema, step, metrics)
        if self.rank == 0:
            print(f"[monitor] step={step} joint_accepted={accepted} "
                  f"bad_checks={self.state['bad_checks']} finite={valid} "
                  f"stop={self.state['stopped']}", flush=True)
        return self.stopped
