"""Provenance-separated chemical labels and immutable feature sidecars.

Unknown is never neutral charge or a single bond. Partial charge, oxidation
state, metal coordination inferred from elements, and distance-only graph
edges are not formal-charge/bond-order evidence. Approximate assignments use
a separate schema/source tag and never acquire explicit-source provenance.
"""
from __future__ import annotations
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import pickle
import re
import numpy as np

SCHEMA = "prism.chemistry-features.v1"
INFERRED_SCHEMA = "prism.chemistry-features.v2"
PARTIAL_SCHEMA = "prism.chemistry-features.partial"
APPROXIMATE_SCHEMA = "prism.chemistry-features.approximate"
INFERRED_SCHEMAS = (INFERRED_SCHEMA, PARTIAL_SCHEMA, APPROXIMATE_SCHEMA)
SUPPORTED_SCHEMAS = (SCHEMA, *INFERRED_SCHEMAS)
NUM_BOND_TYPES = 9
UNKNOWN, SINGLE, DOUBLE, TRIPLE, AROMATIC, COORDINATION, DELOCALIZED, QUADRUPLE, IONIC = range(9)
SOURCE_UNKNOWN = 0
SOURCE_EXPLICIT_CIF = 1
SOURCE_SYMMETRY_PROPAGATED = 2
SOURCE_IDENTITY_METADATA = 3
SOURCE_CONSTRAINED_INFERENCE = 4
SOURCE_APPROXIMATE_IDENTITY = 5
MAX_SOURCE = SOURCE_APPROXIMATE_IDENTITY

_NAMES = {
    "s": SINGLE, "single": SINGLE, "sing": SINGLE, "1": SINGLE,
    "d": DOUBLE, "double": DOUBLE, "doub": DOUBLE, "2": DOUBLE,
    "t": TRIPLE, "triple": TRIPLE, "trip": TRIPLE, "3": TRIPLE,
    "a": AROMATIC, "aromatic": AROMATIC, "arom": AROMATIC, "1.5": DELOCALIZED,
    "coordination": COORDINATION, "coordinate": COORDINATION, "coord": COORDINATION,
    "dative": COORDINATION,
    "ionic": IONIC, "ion": IONIC,
    "delocalized": DELOCALIZED, "delocalised": DELOCALIZED, "delo": DELOCALIZED,
    "quadruple": QUADRUPLE, "quad": QUADRUPLE, "q": QUADRUPLE, "4": QUADRUPLE,
}

def parse_bond_type(value) -> int:
    """Decode an explicitly typed bond; unsupported tokens remain unknown.

 Numeric strings are physical bond orders (4=quadruple), not enum IDs.
 Enum integers already inside records are validated by with_unknown_features.
 """
    if value is None: return UNKNOWN
    return _NAMES.get(str(value).strip().strip("'\"").lower(), UNKNOWN)

def parse_formal_charge(value):
    """Parse an integer only after the caller established formal semantics."""
    if value is None: return None
    text=str(value).strip().strip("'\"")
    if text in ("", ".", "?"): return None
    if re.fullmatch(r"\d+[+-]",text): text=text[-1]+text[:-1]
    try: value=float(text)
    except (TypeError,ValueError): return None
    if not np.isfinite(value) or value!=round(value) or not -32768<=value<=32767: return None
    return int(value)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

FEATURE_KEYS = {
    "atom_formal_charge","atom_formal_charge_known","atom_formal_charge_source",
    "edge_bond_type","edge_bond_type_known","edge_bond_type_source",
    "chemical_feature_provenance", "chemical_recovery_nh_locked",
}

def record_digest(record):
    """Stable digest of every original record field, excluding enrichment."""
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,np.ndarray):
            h.update(b"a"+x.dtype.str.encode()+repr(x.shape).encode()+np.ascontiguousarray(x).tobytes())
        elif isinstance(x,np.generic): add(x.item())
        elif isinstance(x,dict):
            h.update(b"{")
            for key in sorted(x): add(str(key));add(x[key])
            h.update(b"}")
        elif isinstance(x,(list,tuple)):
            h.update(b"[")
            for item in x:add(item)
            h.update(b"]")
        else:
            h.update(type(x).__name__.encode()+b":"+repr(x).encode()+b";")
    add({k:v for k,v in record.items() if k not in FEATURE_KEYS})
    return h.hexdigest()

def with_unknown_features(record):
    """Shallow copy, add unknown defaults, and validate categorical semantics."""
    out=dict(record)
    n=len(record["atom_z"]); e=record["edge_index"].shape[1]
    specs=[("atom_formal_charge",n,np.int16),("atom_formal_charge_known",n,np.bool_),
           ("atom_formal_charge_source",n,np.int8),("edge_bond_type",e,np.int8),
           ("edge_bond_type_known",e,np.bool_),("edge_bond_type_source",e,np.int8)]
    for name,size,dtype in specs:
        value=np.asarray(out.get(name,np.zeros(size,dtype=dtype)))
        if value.shape!=(size,):raise ValueError(f"{name}: expected {(size,)}, got {value.shape}")
        if dtype!=np.bool_ and (not np.isfinite(value).all() or not np.equal(value,np.round(value)).all()):
            raise ValueError(name+" must contain finite integers")
        if name=="atom_formal_charge" and ((value<-32768)|(value>32767)).any():
            raise ValueError("formal charge outside int16 storage range")
        if dtype==np.bool_ and not np.isin(value,[False,True,0,1]).all():
            raise ValueError(name+" must contain booleans or 0/1")
        if name=="edge_bond_type" and ((value<0)|(value>=NUM_BOND_TYPES)).any():
            raise ValueError("bond type outside enum range")
        if name.endswith("_source") and ((value<0)|(value>MAX_SOURCE)).any():
            raise ValueError("feature source outside enum range")
        out[name]=value.astype(dtype,copy=False)
    q=out["atom_formal_charge"];qm=out["atom_formal_charge_known"]
    b=out["edge_bond_type"];bm=out["edge_bond_type_known"]
    if (q[~qm]!=0).any():raise ValueError("unknown formal charge must store zero with known=false")
    if ((b<0)|(b>=NUM_BOND_TYPES)).any() or np.any(bm!=(b!=UNKNOWN)):
        raise ValueError("invalid bond type or known mask")
    for stem,known in (("atom_formal_charge",qm),("edge_bond_type",bm)):
        src=out[stem+"_source"]
        if ((src<0)|(src>MAX_SOURCE)).any() or np.any((src!=0)!=known):
            raise ValueError(stem+" provenance must be unknown iff value is unknown")
    return out


def apply_hydrogen_overlay(record, feature, schema=None):
    """Decode full or partial NH without treating weak legacy values as proof.

 A override has no mask and remains fully known. A partial override
 supplies the complete model-known mask; masked values remain stored for
 provenance but do not enter conditioning or NH identity.
 """
    out = dict(record)
    n = len(record["atom_z"])
    out["chemical_recovery_nh_locked"] = np.zeros(n, dtype=bool)
    has_mask = "atom_nh_override_known" in feature
    if "atom_nh_override" not in feature:
        if has_mask:
            raise ValueError("hydrogen known mask requires override values")
        return out
    if schema is not None and schema not in INFERRED_SCHEMAS:
        raise ValueError("hydrogen repair requires an inferred chemistry schema")
    if has_mask and schema is not None and schema not in (PARTIAL_SCHEMA, APPROXIMATE_SCHEMA):
        raise ValueError("partial hydrogen mask requires chemistry schema or ")
    nh = np.asarray(feature["atom_nh_override"])
    if (nh.shape != (n,) or not np.isfinite(nh).all()
            or not np.equal(nh, np.round(nh)).all()
            or ((nh < -32768) | (nh > 32767)).any()):
        raise ValueError("invalid assigned hydrogen counts")
    known = np.asarray(feature["atom_nh_override_known"]) if has_mask else np.ones(n, dtype=bool)
    if known.shape != (n,) or not np.isin(known, [False, True, 0, 1]).all():
        raise ValueError("hydrogen override known mask must be boolean and atom-aligned")
    known = known.astype(bool)
    if ((nh[known] < 0) | (nh[known] > 8)).any():
        raise ValueError("known assigned hydrogen counts outside 0..8")
    out["atom_nh"] = nh.astype(np.int16 if has_mask else np.int8)
    out["atom_nh_known"] = known.copy()
    out["chemical_recovery_nh_locked"] = known.copy()
    return out


def hydrogen_identity_labels(atom_z, nh, known=None):
    """Preserve full-NH identity and distinguish unknown H from known zero."""
    from prism.periodic.elements import symbol_of
    z, values = np.asarray(atom_z), np.asarray(nh)
    mask = np.ones(len(z), dtype=bool) if known is None else np.asarray(known)
    if values.shape != z.shape or mask.shape != z.shape or not np.isin(mask, [False, True, 0, 1]).all():
        raise ValueError("hydrogen identity arrays must be atom-aligned")
    return [f"{symbol_of(int(element))}:{int(h) if observed else '?'}"
            for element, h, observed in zip(z, values, mask.astype(bool))]


class ChemistryFeatureStore:
    """Read-only, content-bound, sparse-label sidecars with a small shard LRU."""
    def __init__(self,manifest_path,expected_sha256="",cache_size=8):
        self.path=Path(manifest_path).resolve()
        raw=self.path.read_bytes()
        self.manifest_sha256=hashlib.sha256(raw).hexdigest()
        if expected_sha256 and expected_sha256!=self.manifest_sha256:
            raise ValueError("chemistry feature manifest SHA256 mismatch")
        self.manifest=json.loads(raw)
        if self.manifest.get("schema") not in SUPPORTED_SCHEMAS:raise ValueError("unsupported chemistry feature schema")
        self.max_source = (3 if self.manifest["schema"] == SCHEMA else
                           5 if self.manifest["schema"] == APPROXIMATE_SCHEMA else 4)
        if self.manifest.get("status")!="complete":raise ValueError("chemistry feature build is incomplete")
        self.shards={}
        for row in self.manifest["shards"]:
            path=str(Path(row["record_shard"]).resolve())
            if path in self.shards:raise ValueError("duplicate chemical feature shard")
            self.shards[path]=row
        self.cache_size=max(1,int(cache_size));self.cache=OrderedDict()
        self.verified_sources=set()

    def enrich(self,record,shard,item):
        shard=str(Path(shard).resolve())
        if shard not in self.shards:raise ValueError("source shard absent from chemistry feature manifest")
        row=self.shards[shard]
        if shard not in self.verified_sources:
            if sha256(shard)!=row["record_shard_sha256"]:raise ValueError("source shard changed")
            self.verified_sources.add(shard)
        if shard not in self.cache:
            path=Path(row["feature_shard"])
            if not path.is_absolute():path=self.path.parent/path
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row["feature_shard_sha256"]:
                raise ValueError("chemistry feature shard changed")
            self.cache[shard]=pickle.loads(raw)
            while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        self.cache.move_to_end(shard)
        values=self.cache[shard]
        if not 0<=int(item)<len(values) or values[int(item)] is None:
            raise ValueError("record is not selected in chemistry feature sidecar")
        feature=values[int(item)]
        if feature["id"]!=record["id"] or feature["record_sha256"]!=record_digest(record):
            raise ValueError("record content differs from chemistry feature binding")
        if feature.get("n_atoms")!=len(record["atom_z"]) or feature.get("n_edges")!=record["edge_index"].shape[1]:
            raise ValueError("chemical feature lengths differ from record")
        out=with_unknown_features(record)
        if self.manifest["schema"] in INFERRED_SCHEMAS:
 # is a cumulative authoritative overlay, including reviewed
 # removals of incorrect source labels.
            for stem in ("atom_formal_charge", "edge_bond_type"):
                out[stem]=np.zeros_like(out[stem])
                out[stem+"_known"]=np.zeros_like(out[stem+"_known"])
                out[stem+"_source"]=np.zeros_like(out[stem+"_source"])
        for stem,size in (("atom_formal_charge",len(record["atom_z"])),
                          ("edge_bond_type",record["edge_index"].shape[1])):
            raw_idx=np.asarray(feature.get(stem+"_index",[]))
            if not np.isfinite(raw_idx).all() or not np.equal(raw_idx,np.round(raw_idx)).all():
                raise ValueError("sparse feature indices must be integers")
            idx=raw_idx.astype(np.int64)
            vals=np.asarray(feature.get(stem+"_value",[]))
            src=np.asarray(feature.get(stem+"_source",[]))
            if not np.isfinite(vals).all() or not np.equal(vals,np.round(vals)).all():
                raise ValueError("sparse chemistry values must be finite integers")
            if not np.isfinite(src).all() or not np.equal(src,np.round(src)).all() or ((src<1)|(src>self.max_source)).any():
                raise ValueError("invalid sparse chemical feature source")
            if stem=="atom_formal_charge" and ((vals<-32768)|(vals>32767)).any():
                raise ValueError("formal charge outside int16 range")
            if stem=="edge_bond_type" and ((vals<=0)|(vals>=NUM_BOND_TYPES)).any():
                raise ValueError("known sparse bond type outside enum range")
            if vals.shape!=idx.shape or src.shape!=idx.shape or len(set(idx.tolist()))!=len(idx):
                raise ValueError("invalid sparse chemistry features")
            if ((idx<0)|(idx>=size)).any():raise ValueError("sparse feature index out of bounds")
            for name in (stem,stem+"_known",stem+"_source"):out[name]=out[name].copy()
            out[stem][idx]=vals;out[stem+"_known"][idx]=True;out[stem+"_source"][idx]=src
        out = apply_hydrogen_overlay(out, feature, self.manifest["schema"])
        if feature.get("inference") is not None:
            if self.manifest["schema"] not in INFERRED_SCHEMAS:
                raise ValueError("inference evidence requires an inferred chemistry schema")
            out["chemical_feature_provenance"] = feature["inference"]
        out = with_unknown_features(out)
        if any((out[stem + "_source"] > self.max_source).any()
               for stem in ("atom_formal_charge", "edge_bond_type")):
            raise ValueError("input provenance is not allowed by this chemistry schema")
        return out

def _listed_operations(raw):
    """CIF symmetry-code indices refer to the original listed operation order."""
    from prism.periodic.symops import parse_xyz_operation,ops_from_symbol
    if raw.xyz_ops:
        parsed=[parse_xyz_operation(text) for text in raw.xyz_ops]
        return np.stack([r for r,t in parsed]),np.stack([t for r,t in parsed])/24
    r,t,_=ops_from_symbol(raw.hall,raw.hm,raw.sg_number)
    return r,t/24

def extract_explicit_features(raw,record,tolerance=1e-4):
    """Map explicit labels onto existing atoms/edges; never create topology."""
    from collections import defaultdict
    from prism.periodic.pipeline import lattice_from_cell
    from prism.periodic.graph import parse_symcode
    from prism.periodic import elements as el
    out=with_unknown_features(record)
    diagnostics={"formal_sites":0,"typed_bonds":0,"unmapped_formal_sites":0,
                 "unmapped_typed_bonds":0,"conflicting_charge_orbits":0,
                 "conflicting_typed_edges":0,"unsupported_bond_tokens":{}}
    formal_sites=[s for s in raw.sites if getattr(s,"formal_charge",None) is not None]
    typed_bonds=[b for b in raw.bonds if b.bond_type is not None]
    diagnostics["formal_sites"]=len(formal_sites);diagnostics["typed_bonds"]=len(typed_bonds)
    if not formal_sites and not typed_bonds:return out,diagnostics
    if raw.cell is None or not np.allclose(lattice_from_cell(raw.cell),record["lattice"],atol=1e-7,rtol=1e-7):
        diagnostics["setting_changed"]=True
        diagnostics["unmapped_formal_sites"]=len(formal_sites)
        diagnostics["unmapped_typed_bonds"]=len(typed_bonds)
        return out,diagnostics
    a=np.asarray(record["lattice"]);frac=np.asarray(record["atom_frac"])
    atom_z=np.asarray(record["atom_z"])
    def match(point,z=None):
        delta=point-frac
        shifts=np.round(delta).astype(np.int64)
        errors=np.linalg.norm((delta-shifts)@a,axis=1)
        good=errors<tolerance
        if z is not None:good&=atom_z==z
        hits=np.flatnonzero(good)
        return (int(hits[0]),shifts[hits[0]]) if len(hits)==1 else None
    def site_point(site):
        if site.frac is None:return None
        return site.frac@np.linalg.inv(a) if raw.has_cartesian_only else site.frac
    charges=defaultdict(set)
    for site in formal_sites:
        element,_,status=el.normalize_symbol(site.type_symbol,site.label)
        if element=="H" or status in ("dummy","unknown") or (site.calc_flag or "").lower()=="dum" or site.occupancy==0:continue
        point=site_point(site)
        found=match(point,el.atomic_number(element)) if point is not None else None
        if found is None:diagnostics["unmapped_formal_sites"]+=1;continue
        charges[int(record["atom_orbit"][found[0]])].add(int(site.formal_charge))
    for orbit,values in charges.items():
        if len(values)!=1:diagnostics["conflicting_charge_orbits"]+=1;continue
        mask=record["atom_orbit"]==orbit
        out["atom_formal_charge"][mask]=next(iter(values))
        out["atom_formal_charge_known"][mask]=True
        out["atom_formal_charge_source"][mask]=SOURCE_SYMMETRY_PROPAGATED
    labels=defaultdict(list)
    for site in raw.sites:labels[str(site.label)].append(site)
    try:listed_r,listed_t=_listed_operations(raw)
    except Exception:
        diagnostics["unmapped_typed_bonds"]=len(typed_bonds);return out,diagnostics
    edges={}
    for k,((i,j),shift) in enumerate(zip(record["edge_index"].T,record["edge_shift"])):
        edges[(int(i),int(j),*map(int,shift))]=k
    assignments=defaultdict(set)
    for bond in typed_bonds:
        kind=parse_bond_type(bond.bond_type)
        if kind==UNKNOWN:
            token=str(bond.bond_type)
            diagnostics["unsupported_bond_tokens"][token]=diagnostics["unsupported_bond_tokens"].get(token,0)+1
            continue
        ends=[]
        for label,code in ((bond.label1,bond.symm1),(bond.label2,bond.symm2)):
            sites=labels.get(str(label),[])
            if len(sites)!=1:ends=[];break
            point=site_point(sites[0])
            if point is None:ends=[];break
            try:op,shift=parse_symcode(code)
            except ValueError:ends=[];break
            if not 0<=op<len(listed_r):ends=[];break
            ends.append(point@listed_r[op].T+listed_t[op]+shift)
        if len(ends)!=2:diagnostics["unmapped_typed_bonds"]+=1;continue
        mapped=0
        for r,t in zip(record["ops_rot"],record["ops_trans"]/24):
            left,right=match(ends[0]@r.T+t),match(ends[1]@r.T+t)
            if left is None or right is None:continue
            i,si=left;j,sj=right;shift=sj-si
            key=(i,j,*map(int,shift));rev=(j,i,*map(int,-shift))
            if key not in edges or rev not in edges:continue
            assignments[edges[key]].add(kind);assignments[edges[rev]].add(kind);mapped+=1
        if not mapped:diagnostics["unmapped_typed_bonds"]+=1
    for edge,values in assignments.items():
        if len(values)!=1:diagnostics["conflicting_typed_edges"]+=1;continue
        out["edge_bond_type"][edge]=next(iter(values))
        out["edge_bond_type_known"][edge]=True
        out["edge_bond_type_source"][edge]=SOURCE_SYMMETRY_PROPAGATED
    return with_unknown_features(out),diagnostics

def _parse_moiety(text):
    """Strict flat CIF moiety grammar; return None for ambiguous notation."""
    if not text:return None
    parts=[];start=0;depth=0
    for i,char in enumerate(text):
        if char=="(":depth+=1
        elif char==")":depth-=1
        elif char=="," and depth==0:parts.append(text[start:i]);start=i+1
        if depth<0:return None
    if depth:return None
    parts.append(text[start:])
    result=[]
    for part in parts:
        part=part.strip().strip("'\"")
        multiplier=1
        repeated=re.fullmatch(r"(\d+)\s*\((.*)\)",part)
        if repeated:multiplier=int(repeated.group(1));part=repeated.group(2).strip()
        charge=None
        charged=re.fullmatch(r"(.*?)\s+(\d*[+-]|[+-]\d+)",part)
        if charged:
            part=charged.group(1).strip()
            token=charged.group(2)
            charge=parse_formal_charge(("1"+token) if token in ("+","-") else token)
        terms=list(re.finditer(r"([A-Z][a-z]?)\s*(\d*(?:\.\d+)?)",part))
        if not terms or re.sub(r"([A-Z][a-z]?)\s*(\d*(?:\.\d+)?)","",part).strip():return None
        counts={}
        for term in terms:
            element=term.group(1);number=float(term.group(2)) if term.group(2) else 1.
            if number<=0 or number!=round(number):return None
            counts[element]=counts.get(element,0)+int(number)
        if multiplier<1:return None
        result.append((multiplier,counts,charge))
    return result

def add_monatomic_moiety_charges(record):
    """An explicitly charged, matched monatomic ion has that formal charge.

 No atom charges are distributed over polyatomic moieties. Hydrogen-bearing
 components, partial occupancy/disorder and non-unique counts remain unknown.
 """
    from collections import Counter,defaultdict
    from prism.periodic import elements as el
    out=with_unknown_features(record)
    meta=record.get("meta",{})
    parsed=_parse_moiety(meta.get("formula_moiety"))
    diag={"mapped_atoms":0,"explicit_zero_atoms":0,"status":"no_eligible_moiety"}
    if parsed is None:return out,diag
    z=meta.get("z")
    if z is None or not np.isfinite(z) or z<1 or z!=round(z):return out,diag
    if set(record.get("flags",[]))&{"partial_occupancy","disorder_overlap_heavy_removed","formula_mismatch"}:
        diag["status"]="quality_ambiguity";return out,diag
    expected=Counter()
    ions=defaultdict(list)
    for multiplier,counts,charge in parsed:
        for element,count in counts.items():
            if element!="H":expected[element]+=multiplier*int(z)*count
        if charge is not None and len(counts)==1 and "H" not in counts:
            element,count=next(iter(counts.items()))
            if count==1:ions[element].append((charge,multiplier*int(z)))
    if dict(expected)!=meta.get("composition",{}):
        diag["status"]="cell_composition_mismatch";return out,diag
    if not ions:return out,diag
    component=record["atom_component"]
    sizes=np.bincount(component,minlength=len(record["component_dim"]))
    degree=np.bincount(record["edge_index"][0],minlength=len(record["atom_z"]))
    eligible=(sizes[component]==1)&(record["component_dim"][component]==0)&(degree==0)
    eligible&=record["atom_nh_known"]&(record["atom_nh"]==0)
    for element,options in ions.items():
        charges={value for value,_ in options}
        if len(charges)!=1:continue
        try:atomic_number=el.atomic_number(element)
        except (KeyError,ValueError):continue
        mask=eligible&(record["atom_z"]==atomic_number)
        if int(mask.sum())!=sum(number for _,number in options):continue
        value=next(iter(charges))
        conflicts=out["atom_formal_charge_known"]&mask&(out["atom_formal_charge"]!=value)
        if conflicts.any():continue
        new=mask&~out["atom_formal_charge_known"]
        out["atom_formal_charge"][new]=value
        out["atom_formal_charge_known"][new]=True
        out["atom_formal_charge_source"][new]=SOURCE_IDENTITY_METADATA
        diag["mapped_atoms"]+=int(new.sum())
        if value==0:diag["explicit_zero_atoms"]+=int(new.sum())
    diag["status"]="mapped" if diag["mapped_atoms"] else "ambiguous_or_unmapped"
    return with_unknown_features(out),diag
