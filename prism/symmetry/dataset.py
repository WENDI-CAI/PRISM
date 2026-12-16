"""Inputs for the symmetry predictor; private simulation fields stay separate.

Finite crystals expose distinct molecular components and reduced stoichiometry.
Periodic crystals expose a chemical quotient graph with typed cross-cell edges,
but not edge translations, lattice, coordinates, symmetry operations or SG.
The latter assumes that the quotient topology is supplied by the user; it is
not a formula-only predictor. Z is supervised only for finite components.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import fields, replace
from functools import reduce
import math
import numpy as np
import torch
from torch.utils.data import Dataset
from prism.manifold.data import ShardCache, _component_types_for_sample
from prism.simulation.data import validate_chemical_record, record_content_digest
from prism.simulation.contracts import CrystalStructure
Z_CLASSES = 32  # Z = 1..31, class 31 collects Z >= 32
CRYSTAL_SYSTEM = [(2, 0), (15, 1), (74, 2), (142, 3), (167, 4), (194, 5), (230, 6)]

def crystal_system(sg: int) -> int:
    for upper, k in CRYSTAL_SYSTEM:
        if sg <= upper:
            return k
    return 6


PUBLIC_GRAPH_KEYS = frozenset(('z','nh','nh_count','nh_known','hyb','charge','charge_known',
    'edges','bond_type','bond_known','mol','mol_batch','stoich'))
PREDICTOR_VERSION = 'prism-symmetry-predictor'


def public_graph(rec):
    """Return graph conditioning and labels; never return cell multiplicity as input."""
    comp=np.asarray(rec['atom_component'],dtype=np.int64)
    dims=np.asarray(rec['component_dim'],dtype=np.int64)
    finite=bool(np.all(dims==0))
    types=_component_types_for_sample(rec)
    counts=np.bincount(types)
    distinct=np.flatnonzero(counts)
    z_units=reduce(math.gcd,counts[distinct].tolist()) if finite else 1
    edges=np.asarray(rec['edge_index'],dtype=np.int64)
    known=np.asarray(rec['atom_nh_known'],dtype=bool)
    exact=np.where(known,np.asarray(rec['atom_nh'],dtype=np.int64),0)
    charge_known=np.asarray(rec['atom_formal_charge_known'],dtype=bool)
    charge=np.where(charge_known,np.asarray(rec['atom_formal_charge'],dtype=np.int64),0)
 # For periodic crystals keep the full quotient graph. Translated edges,
 # including self loops, remain distinct typed edges; translations are private.
    groups=([np.flatnonzero(comp==np.flatnonzero(types==t)[0]) for t in distinct]
            if finite else [np.arange(len(comp))])
    stoich=counts[distinct]//z_units if finite else np.ones(1,dtype=np.int64)
    atom_fields={'z':np.asarray(rec['atom_z'],dtype=np.int64),'nh':np.where(known,exact.clip(0,4),5),
        'nh_count':exact,'nh_known':known,'hyb':np.asarray(rec['atom_hyb'],dtype=np.int64).clip(0,4),
        'charge':charge,'charge_known':charge_known}
    out={k:[] for k in atom_fields};out.update(mol=[],edges=[],bond_type=[],bond_known=[])
    offset=0
    for m,members in enumerate(groups):
        local=np.full(len(comp),-1,dtype=np.int64);local[members]=np.arange(len(members))+offset
        keep=(local[edges[0]]>=0)&(local[edges[1]]>=0)
        for k,v in atom_fields.items():out[k].append(v[members])
        out['mol'].append(np.full(len(members),m,dtype=np.int64))
        out['edges'].append(local[edges[:,keep]])
        out['bond_type'].append(np.asarray(rec['edge_bond_type'],dtype=np.int64)[keep])
        out['bond_known'].append(np.asarray(rec['edge_bond_type_known'],dtype=bool)[keep])
        offset+=len(members)
    graph={k:np.concatenate(v,axis=1 if k=='edges' else 0) for k,v in out.items()}
    graph['stoich']=stoich
    n_formula=float(sum(int(c)*len(group) for c,group in zip(stoich,groups)))
    return graph, {'z':min(z_units,Z_CLASSES)-1,'z_valid':finite,'n_heavy_formula':n_formula}


def structure_from_record(rec,entry):
    tensor=lambda value:torch.from_numpy(np.asarray(value).copy())
    known=np.asarray(rec['atom_nh_known'],dtype=bool)
    return CrystalStructure(
        atomic_numbers=tensor(rec['atom_z']).long(),frac=tensor(rec['atom_frac']).double(),
        lattice=tensor(rec['lattice']).double(),spacegroup=int(rec['sg_number']),
        ops_rot=tensor(rec['ops_rot']).long(),ops_trans24=tensor(rec['ops_trans']).long(),
        hydrogen_counts=tensor(np.where(known,rec['atom_nh'],0)).long(),
        edge_index=tensor(rec['edge_index']).long(),edge_shift=tensor(rec['edge_shift']).long(),
        formal_charges=tensor(rec['atom_formal_charge']).long(),
        formal_charge_known=tensor(rec['atom_formal_charge_known']).bool(),
        bond_types=tensor(rec['edge_bond_type']).long(),bond_type_known=tensor(rec['edge_bond_type_known']).bool(),
        record_id=entry['id'],family_id=entry['family_id'],split=entry['split'],
        chemical_record_digest=entry['record_sha256']).validate()


class SymmetryDataset(Dataset):
    def __init__(self,entries,cache_capacity=2):
        self.entries=entries;self.cache=ShardCache(capacity=cache_capacity);self._verified=OrderedDict()
    def __len__(self):return len(self.entries)
    def __getitem__(self,item):
        item=item[1] if isinstance(item,tuple) else item
        entry=self.entries[item];shard=self.cache.get(entry['shard']);rec=shard[entry['item']]
        generation=self._verified.get(entry['shard'])
        if generation is None or generation[0] is not shard:
            generation=(shard,set());self._verified[entry['shard']]=generation
        self._verified.move_to_end(entry['shard'])
        while len(self._verified)>self.cache.capacity:self._verified.popitem(last=False)
        key=(entry['item'],entry['record_sha256'])
        if key not in generation[1]:
            validate_chemical_record(rec)
            if rec['id']!=entry['id'] or len(rec['atom_z'])!=entry['n_atoms'] or record_content_digest(rec)!=entry['record_sha256']:
                raise ValueError(' predictor record identity mismatch')
            generation[1].add(key)
        graph,labels=public_graph(rec)
        sg=int(rec['sg_number']);n=len(rec['atom_z'])
        labels.update(sg=sg,system=crystal_system(sg),
            log_vpa=math.log(float(np.linalg.det(rec['lattice']))/n))
        return {'graph':graph,'labels':labels,'structure':structure_from_record(rec,entry)}


def collate_symmetry(samples):
    nodes=np.cumsum([0]+[len(s['graph']['z']) for s in samples])
    mols=np.cumsum([0]+[len(s['graph']['stoich']) for s in samples])
    out={}
    for name in samples[0]['graph']:
        values=[s['graph'][name]+(nodes[i] if name=='edges' else mols[i] if name=='mol' else 0)
                if name in ('edges','mol') else s['graph'][name] for i,s in enumerate(samples)]
        out[name]=torch.from_numpy(np.concatenate(values,axis=1 if name=='edges' else 0))
    out['mol_batch']=torch.from_numpy(np.concatenate([np.full(len(s['graph']['stoich']),i,dtype=np.int64) for i,s in enumerate(samples)]))
    labels={k:torch.tensor([s['labels'][k] for s in samples],
        dtype=torch.bool if k=='z_valid' else torch.float32 if k in ('log_vpa','n_heavy_formula') else torch.long)
        for k in samples[0]['labels']}
    assert set(out)==PUBLIC_GRAPH_KEYS
    return [s['structure'] for s in samples],out,labels


def structure_to(structure,device):
    return replace(structure,**{f.name:getattr(structure,f.name).to(device,non_blocking=True)
        for f in fields(structure) if torch.is_tensor(getattr(structure,f.name))})


@torch.no_grad()
def synthesize_observations(structures,simulation,step,generator,*,diagnostics=None,device=None):
    """Use the same physical sampler/renderer and public adapter as generation."""
    from prism.simulation.engine import resolve_config,render_scene,draw_scene_seeds
    from prism.simulation.sampling import sample_scene
    from prism.simulation.observation import adapt_observation
    cfg=resolve_config(simulation)
    if cfg.high_fidelity_fraction!=0:
        raise ValueError(' predictor HF replay schedule is not prepared; high_fidelity_fraction must be 0')
 # Keep private structures on CPU when an explicit render device is given.
 # Public graph tensors are independently placed on the model device.
    if not structures:
        raise ValueError('synthesize_observations requires at least one structure')
    output_device=torch.device(structures[0].lattice.device if device is None else device)
    if device is None and any(s.lattice.device != output_device for s in structures):
        raise ValueError('mixed structure devices require an explicit render device')
    seeds=draw_scene_seeds(len(structures),device=output_device,generator=generator)
    channels=[]
    for i,(s,seed) in enumerate(zip(structures,seeds)):
        pool=tuple(v for j,v in enumerate(structures) if i!=j and v.split==s.split and v.family_id!=s.family_id)
        scene,spec=sample_scene(s,cfg,seed,step,validation=s.split!='train',phase_pool=pool)
        if not scene.target.label_valid or not scene.target.target_present or scene.target.ambiguous:
            raise ValueError('invalid symmetry training target')
        result=render_scene(scene,spec,cfg,device=output_device)
        if diagnostics is not None:
            diagnostics['observations']=diagnostics.get('observations',0)+1
            for call in result.audit.get('instrument_integration',{}).get('calls',[]):
                for key in ('fast_source_count','fallback_count'):
                    diagnostics[key]=diagnostics.get(key,0)+int(call.get(key,0))
                fallback_rows=call.get('sources',[]) or [call]
                for row in fallback_rows:
                    reason=row.get('fallback_reason')
                    if reason:
                        key='fallback_'+reason
                        diagnostics[key]=diagnostics.get(key,0)+1
            for phase in result.audit.get('scattering',[]):
                cache=phase.get('structure_cache',{})
                for key in ('computed_reflections','reused_reflections'):
                    name='cache_'+key
                    diagnostics[name]=diagnostics.get(name,0)+int(cache.get(key,0))
        channels.append(adapt_observation(result.observation,cfg.grid).channels)
    return torch.stack(channels)


def component_graphs(rec: dict) -> dict:
    """Distinct molecular components (one representative each) and stoichiometry."""

    comp = rec["atom_component"].astype(np.int64)
    ctype = rec["component_type"].astype(np.int64)
    n_comp = len(ctype)
    counts = np.bincount(ctype, minlength=int(ctype.max()) + 1 if n_comp else 0)
    types = np.flatnonzero(counts)
    z_units = int(reduce(math.gcd, counts[types].tolist())) if len(types) else 1
    ei = rec["edge_index"].astype(np.int64)
    nh = np.where(rec["atom_nh_known"], rec["atom_nh"].astype(np.int64).clip(0, 4), 5)
    atoms_z, atoms_nh, atoms_hyb, atom_mol, edges, stoich = [], [], [], [], [], []
    offset = 0
    for m, t in enumerate(types):
        rep = int(np.flatnonzero(ctype == t)[0])  # first component instance of this type
        members = np.flatnonzero(comp == rep)
        local = -np.ones(len(comp), dtype=np.int64)
        local[members] = np.arange(len(members)) + offset
        if ei.size:
            keep = np.isin(ei[0], members) & np.isin(ei[1], members)
            edges.append(local[ei[:, keep]])
        atoms_z.append(rec["atom_z"][members].astype(np.int64))
        atoms_nh.append(nh[members])
        atoms_hyb.append(rec["atom_hyb"][members].astype(np.int64).clip(0, 4))
        atom_mol.append(np.full(len(members), m, dtype=np.int64))
        stoich.append(counts[t] // z_units)
        offset += len(members)
    return {
        "g_z": np.concatenate(atoms_z),
        "g_nh": np.concatenate(atoms_nh),
        "g_hyb": np.concatenate(atoms_hyb),
        "g_mol": np.concatenate(atom_mol),
        "g_edges": np.concatenate(edges, axis=1) if edges else np.zeros((2, 0), dtype=np.int64),
        "g_stoich": np.array(stoich, dtype=np.int64),
        "z_units": z_units,
    }

