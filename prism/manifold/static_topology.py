"""Transport only source-bound topology across workers, pinning and devices.

Preparation runs after augmentation, once per collated batch. Derived tensors
contain no coordinates, lattice or matched runtime images. A source mutation
invalidates the plan; dynamic geometry lives in the separate ordinary cache.
Pickling checks the source binding before transport and rebinds the received
Tensor identities, whose addresses and version counters can change over IPC.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass

from torch import Tensor


def _bind_entities(batch):
    from prism.manifold.entities import ENTITY_FIELDS, _signature

    if all(getattr(batch, "entity_" + name, None) is not None for name in ENTITY_FIELDS):
        batch._entity_prepared_signature = _signature(batch)


def _entities_valid(batch):
    from prism.manifold.entities import _signature

    signature = getattr(batch, "_entity_prepared_signature", None)
    return signature is None or signature == _signature(batch)


def _discard_entities(values):
    from prism.manifold.entities import ENTITY_FIELDS

    for name in ENTITY_FIELDS:
        values["entity_" + name] = None


def _payload(batch):
    from prism.manifold.periodic_ports import CONNECTION_SCHEMA, _signature

    cached = batch.static_cache.get(CONNECTION_SCHEMA)
    if cached is None or cached[0] != _signature(batch):
        return None
    plan = cached[1]
    topology = batch.static_cache.get("port_contact_topology_v1")
    return plan, topology[1] if topology is not None and topology[0] is plan else None


def _install(batch, payload):
    from prism.manifold.periodic_ports import CONNECTION_SCHEMA, _signature

    if payload is None:
        return
    plan, topology = payload
    batch.static_cache[CONNECTION_SCHEMA] = (_signature(batch), plan)
    if topology is not None:
        batch.static_cache["port_contact_topology_v1"] = (plan, topology)


def _map_tensors(value, transform, memo):
    if value is None:
        return None
    key = id(value)
    if key in memo:
        return memo[key]
    if isinstance(value, Tensor):
        result = transform(value)
    elif isinstance(value, tuple):
        result = tuple(_map_tensors(item, transform, memo) for item in value)
    elif is_dataclass(value):
        result = type(value)(**{field.name: _map_tensors(getattr(value, field.name), transform, memo)
                                for field in fields(value)})
    else:
        raise TypeError(f"unexpected static topology value: {type(value).__name__}")
    memo[key] = result
    return result


def prepare_static_topology(batch):
    """Prepare endpoint capacities and exclusion combinatorics on collate CPU."""
    from prism.manifold.periodic_ports import prepare_connection_plan
    from prism.manifold.port_contacts import _topology

    if batch.atom_valid.device.type != "cpu":
        raise ValueError("static topology must be prepared during CPU collation")
    _bind_entities(batch)
    _topology(batch, prepare_connection_plan(batch))
    return batch


def bind_collated_entities(batch):
    """Bind precomputed metadata before the batch can be edited or transported."""
    _bind_entities(batch)


def transfer_static_topology(source, target, transform):
    payload = _payload(source)
    if not _entities_valid(source):
        _discard_entities(target.__dict__)
        payload = None
    _bind_entities(target)
    _install(target, _map_tensors(payload, transform, {}))


def serialized_batch_state(batch):
    state = batch.__dict__.copy()
    state["cache"] = {}
    state["static_cache"] = {}
    state.pop("_entity_prepared_signature", None)
    payload = _payload(batch)
    if not _entities_valid(batch):
        _discard_entities(state)
        payload = None
    state["_serialized_static_topology"] = payload
    return state


def restore_batch_state(batch, state):
    state = state.copy()
    payload = state.pop("_serialized_static_topology", None)
    batch.__dict__.update(state)
    batch.__post_init__()
    _bind_entities(batch)
    _install(batch, payload)
