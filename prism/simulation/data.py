"""Chemistry-native records; no historical PXRD sticks are accepted."""
from __future__ import annotations
from pathlib import Path
from collections import OrderedDict
import hashlib
import json
import os
import pickle
import random
import numpy as np
import torch
from prism.manifold.data import PeriodicCrystalDataset, collate as crystal_collate, record_to_sample
from .contracts import SIMULATION_VERSION, SceneBatchMetadata

INDEX_SCHEMA='prism.index'
MANIFEST_SCHEMA='prism.dataset'
CHEMICAL_FIELDS=('atom_formal_charge','atom_formal_charge_known','edge_bond_type','edge_bond_type_known','atom_nh_known')


def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def record_content_digest(record):
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,np.ndarray):
            if v.dtype.hasobject:raise ValueError('object arrays are not a stable record contract')
            a=np.ascontiguousarray(v);h.update(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
        elif isinstance(v,np.generic):add(v.item())
        elif isinstance(v,dict):
            for k in sorted(v):h.update(str(k).encode()+b':');add(v[k]);h.update(b';')
        elif isinstance(v,(tuple,list)):
            h.update(b'[')
            for x in v:add(x);h.update(b',')
            h.update(b']')
        elif v is None or isinstance(v,(str,int,float,bool)):h.update(json.dumps(v,allow_nan=False,sort_keys=True).encode())
        else:raise ValueError(f'unsupported record value for content identity: {type(v)}')
    add(record);return h.hexdigest()


def validate_chemical_record(rec):
    missing=[k for k in CHEMICAL_FIELDS if k not in rec]
    if missing:raise ValueError(f' requires chemistry-native records; missing {missing}')
    n=len(rec['atom_z']);e=np.asarray(rec['edge_index']).shape[1]
    for name in ('atom_nh','atom_formal_charge','atom_formal_charge_known','atom_nh_known'):
        if np.asarray(rec[name]).shape!=(n,):raise ValueError(f'invalid {name} shape')
    for name in ('edge_bond_type','edge_bond_type_known'):
        if np.asarray(rec[name]).shape!=(e,):raise ValueError(f'invalid {name} shape')
    for name in ('atom_nh','atom_formal_charge','edge_bond_type'):
        value=np.asarray(rec[name])
        if not np.isfinite(value).all() or not np.equal(value,np.round(value)).all():
            raise ValueError(f'{name} must contain finite integers')
    for name in ('atom_nh_known','atom_formal_charge_known','edge_bond_type_known'):
        if np.asarray(rec[name]).dtype!=np.bool_:raise ValueError(f'{name} must be boolean')
    known_nh=np.asarray(rec['atom_nh'])[np.asarray(rec['atom_nh_known'])]
    if np.any(known_nh<0):raise ValueError('known hydrogen counts must be nonnegative')
    from prism.periodic.chemical_features import NUM_BOND_TYPES
    bonds=np.asarray(rec['edge_bond_type'])
    if np.any(bonds<0) or np.any(bonds>=NUM_BOND_TYPES):raise ValueError('unsupported periodic bond type')
    return rec


def validate_index(index):
    if index.get('schema')!=INDEX_SCHEMA or index.get('simulation_version')!=SIMULATION_VERSION:
        raise ValueError('Old PXRD indexes are retired; a chemistry-native index is required')
    if not index.get('source_commit') or index.get('chemistry_contract')!='inline_verified':raise ValueError('unbound source/chemistry contract')
    policy=index.get('family_split_policy','all_splits_disjoint')
    if policy not in ('all_splits_disjoint','train_holdout_disjoint'):raise ValueError('unsupported family split policy')
    families={};ids=set()
    for split in ('train','val','test'):
        for e in index.get(split,[]):
            required={'id','shard','item','n_atoms','family_id','record_sha256','split'}
            if required-set(e):raise ValueError(f'incomplete index entry: {required-set(e)}')
            if e['split']!=split or not e['family_id']:raise ValueError('invalid split/family binding')
            if len(e['record_sha256'])!=64:raise ValueError('invalid record digest')
            if e['id'] in ids:raise ValueError('duplicate structure identity across index')
            ids.add(e['id'])
            seen=families.setdefault(e['family_id'],set())
            if seen and split not in seen and (policy=='all_splits_disjoint' or split=='train' or 'train' in seen):
                raise ValueError('family leakage across train/holdout or strict split boundary')
            seen.add(split)
            if any(k in e for k in ('pxrd','pxrd_id','pxrd_record_sha256')):raise ValueError(' must not inherit truth-side diffraction caches')
    return index


def validate_dataset_manifest(path,index_path=None):
    path=Path(path).expanduser().resolve()
    if not path.is_file():raise FileNotFoundError(f' data pending migration: missing {path}. Wait for the new PRISM data transfer and validation.')
    m=json.loads(path.read_text())
    if m.get('schema')!=MANIFEST_SCHEMA or m.get('status')!='ready' or m.get('simulation_version')!=SIMULATION_VERSION:
        raise ValueError(' dataset is not validated and ready')
    index=Path(m['index'])
    if not index.is_absolute():index=path.parent/index
    index=index.resolve()
    if index_path and Path(index_path).expanduser().resolve()!=index:raise ValueError('configured index differs from dataset manifest')
    if not index.is_file() or file_sha256(index)!=m.get('index_sha256'):raise ValueError(' index content mismatch')
    with index.open('rb') as f:validate_index(pickle.load(f))
    return m


class PXRDDataset(PeriodicCrystalDataset):
    def __init__(self,entries,model_conditions_receipt="",model_conditions_sha256="",**kwargs):
        self.model_conditions = None
        if model_conditions_receipt or model_conditions_sha256:
            from .model_conditions import ModelConditionStore
            self.model_conditions = ModelConditionStore(model_conditions_receipt, model_conditions_sha256, cache_size=kwargs.get("cache_capacity", 24))
        if kwargs.get('chemistry_features_manifest'):
            raise ValueError(' uses finalized inline chemistry; materialize an audited sidecar before indexing')
        super().__init__(entries,**kwargs)
        self._verified=OrderedDict()
    def __getitem__(self,idx):
        epoch,item=idx if isinstance(idx,tuple) else (self.epoch,idx)
        e=self.entries[item]
        if any(k in e for k in ('pxrd','pxrd_id')):raise ValueError('retired diffraction cache in ')
        shard=self.cache.get(e['shard'])
        rec=shard[e['item']]
        generation=self._verified.get(e['shard'])
        if generation is None or generation[0] is not shard:
            generation=(shard,set());self._verified[e['shard']]=generation
        self._verified.move_to_end(e['shard'])
        while len(self._verified)>self.cache.capacity:self._verified.popitem(last=False)
        key=(e['item'],e['record_sha256'])
        if key not in generation[1]:
            validate_chemical_record(rec)
            if rec.get('id')!=e['id'] or len(rec['atom_z'])!=e['n_atoms'] or record_content_digest(rec)!=e['record_sha256']:
                raise ValueError(' chemistry/structure identity mismatch')
            generation[1].add(key)
 # The bank remains bound to the verified original record. Only the
 # separately audited model conditions receive the sparse overlay.
        if self.model_conditions is not None:
            rec = self.model_conditions.enrich(rec, e)
        rng=random.Random(hash((self.seed,epoch,item))) if self.augment else None
        rec=dict(rec,category=e.get('category',rec.get('category')),lattice_template=e.get('template',rec.get('lattice_template')))
        sample=record_to_sample(rec,augment=self.augment,rng=rng,include_angles=getattr(self,"include_angles",True))
        sample['_sample_identity']=(e['split'],e['family_id'],e['record_sha256'])
        sample['_sample_replay']=e.get('_sample_replay')
        sample['_scheduled_replay']=e.get('_scheduled_replay',False)
        return sample


def prepare_public_lattice_charts(batch):
    """Return a CPU batch carrying charts derived only from public group data.

 Use this after a public inference condition is collated and before to(device).
 Dataset identity, coordinates, lattice values, chemical fields and spectra
 never determine a chart. The ordinary SALA/ collator remains unchanged.
 """
    from dataclasses import replace
    from .lattice_setting import public_lattice_chart
    if any(value.device.type != 'cpu' for value in
           (batch.rot, batch.n_ops, batch.template, batch.sg)):
        raise ValueError('prepare public lattice charts on CPU before device transfer')
    rotations = batch.rot.detach().numpy()
    counts, templates = batch.n_ops.tolist(), batch.template.tolist()
    if len(counts) != batch.batch_size or len(templates) != batch.batch_size:
        raise ValueError('public lattice chart metadata must match batch size')
    values = []
    for rot, count, template in zip(rotations, counts, templates):
        if count < 1 or count > len(rot):
            raise ValueError('public lattice chart operation count is out of bounds')
        values.append(public_lattice_chart(rot[:count], template))
    charts = np.stack(values) if values else np.empty((0, 3, 3), dtype=np.float64)
    changed = np.flatnonzero(np.any(charts != np.eye(3), axis=(1, 2)))
    rhombohedral = np.flatnonzero(np.asarray(templates) == 9)
    result = replace(batch, lattice_chart=torch.from_numpy(charts).double(),
        lattice_chart_nonstandard_indices=torch.from_numpy(changed).long(),
        lattice_chart_rhombohedral_indices=torch.from_numpy(rhombohedral).long(),
        cache={}, static_cache={})
 # dataclasses.replace does not copy the source-binding signature. Rebind
 # only still-valid topology and discard stale entity metadata before the
 # chart-bearing batch enters worker IPC or device transport.
    from prism.manifold.static_topology import transfer_static_topology
    transfer_static_topology(batch, result, lambda value: value)
    return result


def collate_pxrd(samples,compute_graph_mode='optimized', *, entity_features=False, periodic_port_features=False, prepare_quotient_graph=True):
    identities=[s['_sample_identity'] for s in samples]
    batch=prepare_public_lattice_charts(crystal_collate(samples,compute_graph_mode=compute_graph_mode,entity_features=entity_features,periodic_port_features=periodic_port_features,prepare_quotient_graph=prepare_quotient_graph))
    return batch,SceneBatchMetadata(
        splits=tuple(x[0] for x in identities),family_ids=tuple(x[1] for x in identities),record_digests=tuple(x[2] for x in identities),
        replay_files=tuple((s.get('_sample_replay') or {}).get('file') for s in samples),
        replay_sha256=tuple((s.get('_sample_replay') or {}).get('file_sha256') for s in samples),
        replay_keys=tuple((s.get('_sample_replay') or {}).get('scene_key') for s in samples),
        scheduled_replay=all(s.get('_scheduled_replay',False) for s in samples))
