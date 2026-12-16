"""Frozen observation replacement without changing structure sampling weights."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import math
import re
import torch
from .contracts import SIMULATION_VERSION, Q_ADAPTER_VERSION, Observation, SimulationResult, Target
from .data import file_sha256

REGIMES=('common','single_tail','joint_tails','near_no_information')

def implementation_runtime_versions():
    """Auditable compiler/library identity without initializing a CUDA device."""
    versions = {}
    for package in ("torch", "numpy", "gemmi", "triton"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "absent"
    versions["torch_cuda_build"] = str(torch.version.cuda or "none")
    return versions


@lru_cache(maxsize=1)
def implementation_digest():
    root=Path(__file__).resolve().parents[1]
    names=['simulation/contracts.py','simulation/scattering.py','simulation/scene.py',
           'simulation/instrument.py','simulation/instrument_fast.py','simulation/scattering_cache.py','simulation/scattering_grouped.py',
           'simulation/detector.py','simulation/observation.py',
           'simulation/sampling.py','simulation/engine.py','physics.py']
    h=hashlib.sha256()
    for name in names:
        h.update(name.encode());h.update((root/name).read_bytes())
    for package, version in implementation_runtime_versions().items():
        h.update(f'{package}:{version}'.encode())
    return h.hexdigest()


def load_catalog(path):
    path=Path(path).expanduser().resolve()
    if not path.is_file():raise FileNotFoundError(' high-fidelity replay catalog is not prepared: '+str(path))
    doc=json.loads(path.read_text())
    if (doc.get('schema')!='prism.replay-catalog' or doc.get('status')!='frozen'
            or doc.get('simulation_version')!=SIMULATION_VERSION or doc.get('q_adapter_version')!=Q_ADAPTER_VERSION):
        raise ValueError('replay catalog is not frozen with compatible observation semantics')
    if doc.get('implementation_sha256')!=implementation_digest():raise ValueError('replay forward implementation changed; revalidate the catalog')
    if not isinstance(doc.get('entries'),list):raise ValueError('replay catalog entries must be a list')
    records={};families={};seen=set();verified={}
    for e in doc['entries']:
        if e.get('target_kind')!='periodic_reference' or e.get('target_transform')!='identity':raise ValueError('only identity periodic-reference replay labels are supported')
        if e.get('label_valid') is not True or e.get('target_present') is not True or e.get('ambiguous') is not False:raise ValueError('replay target is not a valid unique training target')
        if e.get('regime') not in REGIMES:raise ValueError('unknown replay regime')
        for key in ('record_id','record_sha256','split','family_id','scene_key','file','file_sha256'):
            if not isinstance(e.get(key),str) or not e[key]:raise ValueError('incomplete replay identity: '+key)
        for key in ('record_sha256','scene_key','file_sha256'):
            if not re.fullmatch(r'[0-9a-f]{64}',e[key]):raise ValueError('invalid replay SHA256: '+key)
        if e['split'] not in ('train','val','test'):raise ValueError('invalid replay split')
        identity=(e['record_sha256'],e['split'],e['family_id'])
        if e['record_id'] in records and records[e['record_id']]!=identity:raise ValueError('replay record identity or split conflict')
        records[e['record_id']]=identity
        if e['family_id'] in families and families[e['family_id']]!=e['split']:raise ValueError('replay family crosses split')
        families[e['family_id']]=e['split']
        if e['scene_key'] in seen:raise ValueError('duplicate replay scene entry')
        seen.add(e['scene_key'])
        file=Path(e['file']);file=file if file.is_absolute() else path.parent/file
        if not file.is_file():raise FileNotFoundError(file)
        file=file.resolve()
        if file not in verified:verified[file]=file_sha256(file)
        if verified[file]!=e['file_sha256']:raise ValueError('replay artifact checksum changed')
        e['file']=str(file)
    return doc


def _allocate_masks(buckets,counts):
    """Integral max-flow on at most 15 eligibility masks and four regimes."""
    masks=sorted(buckets);source=0;sink=20
    capacity=[[0]*21 for _ in range(21)]
    for mask in masks:
        capacity[source][mask]=len(buckets[mask])
        for j in range(4):
            if mask&(1<<j):capacity[mask][16+j]=len(buckets[mask])
    for j,count in enumerate(counts):capacity[16+j][sink]=count
    residual=[row[:] for row in capacity];total=0
    while True:
        parent=[-1]*21;parent[source]=source;queue=[source]
        for u in queue:
            for v in range(21):
                if parent[v]<0 and residual[u][v]>0:
                    parent[v]=u;queue.append(v)
            if parent[sink]>=0:break
        if parent[sink]<0:break
        delta=sum(counts);v=sink
        while v!=source:delta=min(delta,residual[parent[v]][v]);v=parent[v]
        v=sink
        while v!=source:
            u=parent[v];residual[u][v]-=delta;residual[v][u]+=delta;v=u
        total+=delta
    if total!=sum(counts):raise ValueError('insufficient per-regime replay coverage without changing structure weights')
    return {mask:[capacity[mask][16+j]-residual[mask][16+j] for j in range(4)] for mask in masks}


def schedule_replays(entries,config,*,split,seed=0):
    """Replace observations on existing slots; never duplicate/oversample records.

 A fixed schedule uses exact feasible regime quotas via a tiny max-flow.
 Insufficient coverage fails rather than silently reducing the requested quota.
 """
    fraction=float(config.high_fidelity_fraction)
    weights=config.regime_weights
    if not math.isfinite(fraction) or not 0<=fraction<=1:raise ValueError('invalid replay fraction')
    if len(weights)!=4 or any(not math.isfinite(w) or w<0 for w in weights) or abs(sum(weights)-1)>1e-8:raise ValueError('invalid replay regime weights')
    result=[dict(e,_v2_scheduled_replay=True) for e in entries]
    number=int(round(len(result)*fraction))
    if number==0:return result,{'requested_fraction':fraction,'actual_fraction':0.,'structures':len(result),'replay_structures':0}
    if not config.replay_catalog:raise FileNotFoundError('high_fidelity_fraction>0 requires a frozen replay_catalog; no random-cache fallback')
    catalog=load_catalog(config.replay_catalog)
    matches={}
    for e in catalog['entries']:
        if e['split']==split:matches.setdefault((e['record_id'],e['record_sha256'],e['family_id']),{}).setdefault(e['regime'],[]).append(e)
    eligible={i:matches[(e['id'],e['record_sha256'],e['family_id'])] for i,e in enumerate(entries)
              if (e['id'],e['record_sha256'],e['family_id']) in matches}
    if len(eligible)<number:
        raise ValueError(f'replay coverage permits {len(eligible)}/{len(entries)} structures, below requested {number}; prepare more references or explicitly revise the fraction')
    counts=[math.floor(number*w) for w in weights]
    rest=number-sum(counts)
    remainder=sorted(range(4),key=lambda j:(-(number*weights[j]-counts[j]),j))
    for j in remainder[:rest]:counts[j]+=1
    buckets={}
    for i,regimes in eligible.items():
        mask=sum(1<<j for j,r in enumerate(REGIMES) if r in regimes)
        buckets.setdefault(mask,[]).append(i)
    allocation=_allocate_masks(buckets,counts)
    used=set()
    for mask,indices in buckets.items():
        indices.sort(key=lambda i:hashlib.sha256(f'{seed}:{split}:{entries[i]["id"]}'.encode()).digest())
        start=0
        for regime,need in zip(REGIMES,allocation[mask]):
            for i in indices[start:start+need]:
                choices=sorted(eligible[i][regime],key=lambda e:e['scene_key'])
                j=int.from_bytes(hashlib.sha256(f'{seed}:{entries[i]["id"]}:{regime}'.encode()).digest()[:8],'big')%len(choices)
                result[i]['_sample_replay']=dict(choices[j]);used.add(i)
            start+=need
    assert len(result)==len(entries) and len(used)==number
    return result,{'requested_fraction':fraction,'actual_fraction':number/max(1,len(entries)),
                  'structures':len(entries),'replay_structures':number,'regimes':dict(zip(REGIMES,counts)),
                  'catalog_sha256':file_sha256(config.replay_catalog),'structure_weights':'unchanged'}


def validate_payload_provenance(payload,key,structure):
    provenance=payload.get('provenance',{})
    if payload.get('schema')!='prism.replay' or payload.get('key')!=key:raise ValueError('replay scene identity mismatch')
    if provenance.get('version')!=SIMULATION_VERSION or provenance.get('q_adapter_version')!=Q_ADAPTER_VERSION:raise ValueError('replay version mismatch')
    if provenance.get('implementation_sha256')!=implementation_digest():raise ValueError('replay implementation mismatch')
    if provenance.get('scene_key')!=key:raise ValueError('replay provenance scene identity mismatch')
    identity=({'id':structure.record_id,'digest':structure.chemical_record_digest,'split':structure.split,'family_id':structure.family_id}
              if structure is not None else {})
    if provenance.get('record_identity')!=identity:raise ValueError('replay target record/chemistry binding mismatch')
    return provenance


def load_scheduled_replay(file,sha256,key,structure,config):
    if file_sha256(file)!=sha256:raise ValueError('replay artifact checksum changed')
    payload=torch.load(file,map_location=structure.lattice.device,weights_only=True)
    provenance=validate_payload_provenance(payload,key,structure)
    audit=payload['audit']
    if not audit.get('label_valid') or not audit.get('target_present') or audit.get('ambiguous'):raise ValueError('unsupported replay label')
    if provenance.get('target_semantics')!='periodic_reference' or provenance.get('target_transform')!='identity':raise ValueError('replay target transform is not identity')
    observation=Observation(**payload['observation']).validate()
    return SimulationResult(observation,Target(structure),audit,dict(provenance,replayed=True))
