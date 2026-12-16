"""Frozen EDF2 geometry supplement; no candidate selection or model execution.

The lattice and periodic matching functions accept coordinates/species only.
Graph, orbit and atom-image metrics require an explicitly bound true condition.
"""
from __future__ import annotations
from itertools import permutations,product,combinations
import math,re
import numpy as np
PROTOCOL='prism.edf2-true-condition-geometry.v1'
SYMPREC_A=0.01
CONDITION_TOL_A=0.001
METRIC_TOL=2.e-5
COVALENT_TYPES=(1,2,3,4,6,7)
MAX_NEIGHBOR_IMAGE_ATOMS=2_000_000

def _lat(value):
 a=np.asarray(value,np.float64)
 if a.shape!=(3,3) or not np.isfinite(a).all() or np.linalg.det(a)<=1.e-9 or np.linalg.svd(a,compute_uv=False).min()<=1.e-7:raise ValueError('invalid positive lattice')
 return a

def _geometry(frac,lattice,z):
 a=_lat(lattice);f=np.asarray(frac,np.float64);z=np.asarray(z,np.int64)
 if f.shape!=(len(z),3) or not len(z) or not np.isfinite(f).all() or (z<=0).any():raise ValueError('invalid full periodic structure')
 return f,a,z

def _proper_fit(a,b):
 u,_,vt=np.linalg.svd(a.T@b);d=np.ones(3);d[-1]=np.sign(np.linalg.det(u@vt));r=(u*d)@vt
 return float(np.linalg.norm(a@r-b)),r

def aligned_lattice(reference_lattice,generated_lattice):
 """Niggli-normalize, then minimize over 24 proper signed axis permutations.

 No volume scaling or deformation is applied. This is the frozen canonical-cell
 alignment protocol; it does not claim an unrestricted GL(3,Z) optimization.
 """
 import spglib
 ref,gen=_lat(reference_lattice),_lat(generated_lattice)
 nr=spglib.niggli_reduce(ref,eps=1.e-5);ng=spglib.niggli_reduce(gen,eps=1.e-5)
 if nr is None or ng is None:raise ValueError('Niggli reduction failed')
 normalized=[];transforms=[]
 for original,reduced in ((ref,nr),(gen,ng)):
  if np.linalg.det(reduced)<0:reduced=-reduced
  transform=np.rint(reduced@np.linalg.inv(original)).astype(np.int64)
  if abs(round(np.linalg.det(transform)))!=1 or not np.allclose(transform@original,reduced,atol=2.e-6,rtol=1.e-6):raise ValueError('Niggli basis is not verified unimodular')
  normalized.append(reduced);transforms.append(transform)
 nr,ng=normalized;best=None
 for axes in permutations(range(3)):
  for signs in product((-1,1),repeat=3):
   m=np.eye(3,dtype=np.int64)[list(axes)]*np.asarray(signs)[:,None]
   if round(np.linalg.det(m))!=1:continue
   err,r=_proper_fit(m@ng,nr)
   if best is None or err<best[0]-1.e-13:best=(err,m,r)
 err,m,r=best
 return dict(status='ok',protocol='niggli_eps1e-5_proper_signed_axis24_SO3_no_scale.v1',
  relative_frobenius_percent=100*err/np.linalg.norm(nr),volume_relative_error_percent=100*abs(np.linalg.det(gen)-np.linalg.det(ref))/np.linalg.det(ref),
  reference_standardization=transforms[0].tolist(),generated_standardization=transforms[1].tolist(),generated_axis_alignment=m.tolist(),rotation=r.tolist(),
  reference_standard_lattice=nr.tolist(),aligned_generated_lattice=(m@ng@r).tolist(),volume_scaled=False,equivalent_basis_scope='Niggli canonical cells and all 24 right-handed signed axis permutations')

def periodic_structure_match(reference_frac,reference_lattice,reference_z,generated_frac,generated_lattice,generated_z):
 """Bidirectional PBC element matching, primitive reduction, no scale/supercell."""
 from pymatgen.core import Structure,Lattice
 from pymatgen.analysis.structure_matcher import StructureMatcher,ElementComparator
 rf,ra,rz=_geometry(reference_frac,reference_lattice,reference_z);gf,ga,gz=_geometry(generated_frac,generated_lattice,generated_z)
 ref=Structure(Lattice(ra),rz.tolist(),rf,coords_are_cartesian=False,to_unit_cell=True)
 gen=Structure(Lattice(ga),gz.tolist(),gf,coords_are_cartesian=False,to_unit_cell=True)
 matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=False,attempt_supercell=False,allow_subset=False,comparator=ElementComparator())
 forward=bool(matcher.fit(ref,gen,symmetric=False));reverse=bool(matcher.fit(gen,ref,symmetric=False))
 return dict(status='ok',matched=forward and reverse,forward=forward,reverse=reverse,
  protocol='pymatgen_full_periodic_element_bidirectional.v1',parameters=dict(ltol=.2,ltol_units='fractional_lattice_lengths',stol=.3,stol_units='fraction_of_average_free_length_(V_per_site)^(1/3)',angle_tol_degrees=5,primitive_cell=True,primitive_tolerance_A=.25,scale=False,attempt_supercell=False,allow_subset=False),
  reference_atoms=len(rz),generated_atoms=len(gz),atom_order_required=False,scope='all modeled sites with periodic boundary conditions; chemistry labels beyond elements and chirality are separate metrics')

def covalent_graph(sample):
 n=len(sample['atom_z']);e=np.asarray(sample['edge_index'],np.int64);s=np.asarray(sample['edge_shift'],np.int64)
 kinds=np.asarray(sample['edge_bond_type'],np.int64);known=np.asarray(sample['edge_bond_type_known'],bool)
 if e.shape!=(2,len(kinds)) or s.shape!=(len(kinds),3) or known.shape!=kinds.shape:raise ValueError('inconsistent typed periodic graph')
 selected=np.isin(kinds,COVALENT_TYPES)&known;unique={}
 for (i,j),image,kind in zip(e[:,selected].T,s[selected],kinds[selected]):
  if not(0<=i<n and 0<=j<n):raise ValueError('graph identity outside full cell')
  key=(int(i),int(j),*map(int,image));back=(int(j),int(i),*map(int,-image));canonical=min(key,back)
  if canonical in unique and unique[canonical]!=int(kind):raise ValueError('conflicting covalent bond labels')
  unique[canonical]=int(kind)
 keys=sorted(unique);edges=np.array([[k[0],k[1]] for k in keys],np.int64).reshape(-1,2).T
 shifts=np.array([k[2:] for k in keys],np.int64).reshape(-1,3)
 return edges,shifts,dict(input_edges=e.shape[1],known_covalent_directed_edges=int(selected.sum()),unique_covalent_image_bonds=len(keys),excluded_unknown_edges=int((~known).sum()),known_covalent_types=list(COVALENT_TYPES),identity_convention='unwrapped native out.frac with fixed public edge_shift')

def covalent_geometry(sample,frac,lattice):
 ref=np.asarray(sample['raw_frac'],np.float64);ra=_lat(sample['lattice']);gen,ga,z=_geometry(frac,lattice,sample['atom_z'])
 edges,shifts,scope=covalent_graph(sample);i,j=edges
 rv=(ref[j]+shifts-ref[i])@ra;gv=(gen[j]+shifts-gen[i])@ga
 rl=np.linalg.norm(rv,axis=1);gl=np.linalg.norm(gv,axis=1);good=rl>1.e-8
 rel=np.full(len(rl),np.nan);rel[good]=np.abs(gl[good]-rl[good])/rl[good]
 neighbors=[set() for _ in z]
 for (a,b),s in zip(edges.T,shifts):
  neighbors[a].add((int(b),*map(int,s)));neighbors[b].add((int(a),*map(int,-s)))
 angles=[]
 for center,nbrs in enumerate(neighbors):
  for left,right in combinations(sorted(nbrs),2):
   lj,ls=left[0],np.asarray(left[1:]);rj,rs=right[0],np.asarray(right[1:])
   def value(f,a):
    x=(f[lj]+ls-f[center])@a;y=(f[rj]+rs-f[center])@a
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return None if den<=1.e-12 else math.degrees(math.acos(float(np.clip(np.dot(x,y)/den,-1,1))))
   r=value(ref,ra);g=value(gen,ga);angles.append(None if r is None or g is None else abs(g-r))
 angle_values=np.array([x for x in angles if x is not None])
 periodic=np.any(shifts!=0,axis=1)
 return dict(status='ok' if len(rl) else 'not_applicable',reason=None if len(rl) else 'no_known_covalent_image_bonds',scope=scope,
  bonds_applicable=len(rl),bonds_valid=int(good.sum()),reference_bond_failures=int((~good).sum()),bond_mean_absolute_relative_error=float(np.mean(rel[good])) if good.any() else None,
  bond_median_absolute_relative_error=float(np.median(rel[good])) if good.any() else None,bond_mean_absolute_relative_error_percent=100*float(np.mean(rel[good])) if good.any() else None,
  periodic_bonds=int(periodic.sum()),periodic_bond_mean_absolute_relative_error=float(np.mean(rel[good&periodic])) if (good&periodic).any() else None,
  angles_applicable=len(angles),angles_valid=len(angle_values),angle_failures=len(angles)-len(angle_values),angle_mean_absolute_error_degrees=float(angle_values.mean()) if len(angle_values) else None,
  angle_status='ok' if len(angle_values) else ('not_applicable' if not angles else 'failed'),mean_scope='equal weight per unique image bond / centered unordered image-neighbor pair; target aggregation retains counts')

def periodic_collisions(sample,frac,lattice):
 from prism.periodic import elements
 from prism.periodic.graph import periodic_pairs_array
 from prism.manifold.audit_metrics import periodic_near_bonds
 f,a,z=_geometry(frac,lattice,sample['atom_z']);edges,shifts,scope=covalent_graph(sample)
 vdw=np.array([elements.vdw_radius(elements.symbol_of(int(x))) for x in z],np.float64)
 cutoff=max(3.6,2*float(vdw.max())-2)
 reach=np.ceil(cutoff*np.linalg.norm(np.linalg.inv(a),axis=0)).astype(int)+1
 image_atoms=math.prod(int(2*r+1) for r in reach)*len(z)
 if image_atoms>MAX_NEIGHBOR_IMAGE_ATOMS:
  return dict(status='resource_limit',reason='exact_neighbor_image_memory_guard',neighbor_image_atoms=image_atoms,limit=MAX_NEIGHBOR_IMAGE_ATOMS,clash_free=False,collision_rate=None,enumeration_complete=False)
 near=periodic_near_bonds(len(z),edges,shifts);i,j,s,dist=periodic_pairs_array(f,a,cutoff)
 eligible=np.array([(int(x),int(y),*map(int,t)) not in near for x,y,t in zip(i,j,s)],bool)
 threshold=np.maximum(0.,vdw[i]+vdw[j]-2.0);clash=eligible&(dist<threshold-1.e-6)
 affected=np.unique(np.r_[i[clash],j[clash]])
 component=np.asarray(sample['atom_component'],np.int64);dim=np.asarray(sample['atom_comp_dim'],np.int64)
 molecular=np.unique(component[dim==0]);hit_components=set(component[affected].tolist());hit_molecules=sum(int(c) in hit_components for c in molecular)
 return dict(status='ok',enumeration_complete=True,contact_cutoff_A=cutoff,threshold='distance < max(0,vdW_i+vdW_j-2.0 A)-1e-6 A',
  exclusions='exact atom-image paths of one or two known covalent bonds; zero self-image excluded; undirected image pairs counted once',
  contact_pairs_total=len(i),eligible_nonbonded_contact_pairs=int(eligible.sum()),colliding_contact_pairs=int(clash.sum()),
  collision_rate=float(clash.sum()/eligible.sum()) if eligible.any() else None,collision_rate_status='ok' if eligible.any() else 'not_applicable_zero_eligible_contacts',collision_rate_denominator='eligible image pairs within the recorded finite contact cutoff',
  clash_free=not bool(clash.any()),atoms_in_collisions=len(affected),atoms=len(z),atom_collision_fraction=len(affected)/len(z),
  molecular_components=len(molecular),collision_free_molecular_components=len(molecular)-hit_molecules,molecule_clash_free_fraction=(len(molecular)-hit_molecules)/len(molecular) if len(molecular) else None,
  molecule_status='ok' if len(molecular) else 'not_applicable_periodic_components_only',neighbor_image_atoms=image_atoms)

def _primitive_direction(value):
 from fractions import Fraction
 from functools import reduce
 value=np.asarray(value,float);k=int(np.argmax(np.abs(value)))
 if abs(value[k])<1.e-10:raise ValueError('zero Wyckoff direction')
 ratios=[Fraction(float(x/value[k])).limit_denominator(96) for x in value]
 denominator=math.lcm(*(x.denominator for x in ratios))
 integer=np.array([x.numerator*(denominator//x.denominator) for x in ratios],np.int64)
 divisor=math.gcd(*(int(x) for x in integer));integer//=divisor
 if np.linalg.norm(np.cross(value,integer))/(np.linalg.norm(value)*np.linalg.norm(integer))>1.e-6:raise ValueError('unresolved rational Wyckoff direction')
 return integer

def _unimodular_completion(direction):
 """Return integer row basis with a primitive integer direction as row zero."""
 v=np.asarray(direction,np.int64).copy();transform=np.eye(3,dtype=np.int64)
 def egcd(a,b):
  old_r,r=abs(a),abs(b);old_s,s=1,0;old_t,t=0,1
  while r:
   q=old_r//r;old_r,r=r,old_r-q*r;old_s,s=s,old_s-q*s;old_t,t=t,old_t-q*t
  return old_r,old_s*(1 if a>=0 else -1),old_t*(1 if b>=0 else -1)
 for j in (1,2):
  a,b=int(v[0]),int(v[j])
  if a==b==0:continue
  g,s,t=egcd(a,b);m=np.eye(3,dtype=np.int64);m[0,0]=s;m[j,0]=t;m[0,j]=-b//g;m[j,j]=a//g
  v=v@m;transform=transform@m
 if not np.array_equal(v,[1,0,0]):raise ValueError('nonprimitive Wyckoff line')
 inverse=np.rint(np.linalg.inv(transform)).astype(np.int64)
 if not np.array_equal(inverse[0],direction) or not np.array_equal(inverse@transform,np.eye(3,dtype=np.int64)):raise ValueError('invalid Wyckoff integer completion')
 return inverse

def _periodic_affine_distance(rep,anchor,basis,dof,lattice):
 """Exact distance to a rational affine Wyckoff subspace modulo Z^3."""
 delta=np.asarray(rep)-np.asarray(anchor);a=np.asarray(lattice)
 if dof==3:return 0.
 if dof==0:
  from pymatgen.core import Lattice
  return float(Lattice(a).get_distance_and_image(rep,anchor)[0])
 if dof==2:
  normal=_primitive_direction(np.cross(basis[0],basis[1]));offset=float(delta@normal)
  return abs(offset-round(offset))/np.linalg.norm(np.linalg.inv(a)@normal)
 direction=_primitive_direction(basis[0]);u=_unimodular_completion(direction);line=direction@a
 projector=np.eye(3)-np.outer(line,line)/np.dot(line,line);b=(u[1:]@a)@projector;point=(delta@a)@projector
 inverse=np.linalg.pinv(b);coefficient=point@inverse;near=np.rint(coefficient);best=float(np.linalg.norm(point-near@b))
 radius=best*np.linalg.norm(inverse,axis=0)+1.e-8
 bounds=[range(math.ceil(coefficient[i]-radius[i]),math.floor(coefficient[i]+radius[i])+1) for i in range(2)]
 for n in product(*bounds):best=min(best,float(np.linalg.norm(point-np.asarray(n)@b)))
 return best

def symmetry_and_sites(sample,record,frac,lattice):
 import spglib
 from pymatgen.core import Lattice
 f,a,z=_geometry(frac,lattice,sample['atom_z']);rot=np.asarray(sample['rot'],np.float64);trans=np.asarray(sample['trans'],np.float64)
 atom_orbit=np.asarray(sample['atom_orbit'],int);atom_op=np.asarray(sample['atom_op'],int);mult=np.asarray(sample['orbit_mult'],int)
 dof=np.asarray(sample['orbit_dof'],int);basis=np.asarray(sample['orbit_basis'],float);anchor=np.asarray(sample['orbit_anchor'],float)
 if atom_orbit.shape!=(len(z),) or atom_op.shape!=atom_orbit.shape or not np.array_equal(np.bincount(atom_orbit,minlength=len(mult)),mult):raise ValueError('condition orbit identity mismatch')
 gram=a@a.T;metric=max(float(np.linalg.norm(r.T@gram@r-gram)/np.linalg.norm(gram)) for r in rot)
 pl=Lattice(a);rows=[];labels=record.get('orbit_wyckoff',[])
 for o in range(len(mult)):
  ids=np.flatnonzero(atom_orbit==o);first=int(ids[0]);operation=int(atom_op[first])
  rep=(f[first]-trans[operation])@np.linalg.inv(rot[operation].T)
  all_images=rep@rot.transpose(0,2,1)+trans
  expected=np.einsum('j,nij->ni',rep,rot[atom_op[ids]])+trans[atom_op[ids]]
  image_error=float(np.linalg.norm((expected-f[ids])@a,axis=1).max())
  periodic_image_error=image_error if image_error<=CONDITION_TOL_A else max(float(pl.get_distance_and_image(x,y)[0]) for x,y in zip(expected,f[ids]))
  distances=pl.get_all_distances(all_images,f[ids])
  closure=float(max(distances.min(1).max(),distances.min(0).max()))
  pair=pl.get_all_distances(f[ids],f[ids]);np.fill_diagonal(pair,np.inf);collapsed=bool((pair<CONDITION_TOL_A).any())
  b=basis[o,:dof[o]];delta=rep-anchor[o];projected=(delta@b.T)@b if len(b) else np.zeros(3)
  native_affine=float(np.linalg.norm((delta-projected)@a));affine=_periodic_affine_distance(rep,anchor[o],b,int(dof[o]),a)
  ok=metric<=METRIC_TOL and periodic_image_error<=CONDITION_TOL_A and closure<=CONDITION_TOL_A and not collapsed and affine<=CONDITION_TOL_A
  rows.append(dict(orbit=o,label=str(labels[o]) if o<len(labels) else None,multiplicity=int(mult[o]),dof=int(dof[o]),special=bool(dof[o]<3),satisfied=bool(ok),
   max_image_error_A=image_error,native_image_gauge_satisfied=image_error<=CONDITION_TOL_A,max_periodic_image_error_A=periodic_image_error,closure_error_A=closure,affine_constraint_error_A=affine,native_affine_gauge_error_A=native_affine,collapsed_multiplicity=collapsed))
 ref_ds=spglib.get_symmetry_dataset((sample['lattice'],sample['raw_frac'],z),symprec=SYMPREC_A,angle_tolerance=-1)
 gen_ds=spglib.get_symmetry_dataset((a,f,z),symprec=SYMPREC_A,angle_tolerance=-1)
 ref_sg=None if ref_ds is None else int(ref_ds.number);gen_sg=None if gen_ds is None else int(gen_ds.number)
 exact_applicable=ref_sg==int(sample['sg']);special=[r for r in rows if r['special']]
 return dict(status='ok',condition_spacegroup=int(sample['sg']),condition_operations=len(rot),metric_relative_error=metric,metric_tolerance=METRIC_TOL,position_tolerance_A=CONDITION_TOL_A,
  conditioned_spacegroup_satisfied=bool(metric<=METRIC_TOL and all(r['satisfied'] for r in rows)),orbits=rows,orbits_applicable=len(rows),orbits_satisfied=sum(r['satisfied'] for r in rows),
  special_orbits_applicable=len(special),special_orbits_satisfied=sum(r['satisfied'] for r in special),special_site_status='ok' if special else 'not_applicable',
  reference_detected_spacegroup=ref_sg,generated_detected_spacegroup=gen_sg,spglib_symprec_A=SYMPREC_A,spglib_angle_tolerance=-1,
  exact_spacegroup_status='ok' if exact_applicable and gen_ds is not None else ('failed' if exact_applicable else 'not_applicable_reference_spacegroup_not_reproduced'),
  exact_spacegroup_match=bool(gen_sg==int(sample['sg'])) if exact_applicable else None,
  wyckoff_contract='bound orbit multiplicity, affine freedom/anchor, operation closure and absence of collapsed images; stored letters are identity labels, not newly inferred classifications')

def chirality_applicability(record):
 keys=[k for k in record if re.search(r'chiral|stereo|(?:^|_)(?:atom_?)?cip(?:$|_|code|label|rank|tag)|enanti|absolute_config',k,re.I)]
 meta=record.get('meta',{})
 nested=[k for k in meta if re.search(r'chiral|stereo|(?:^|_)(?:atom_?)?cip(?:$|_|code|label|rank|tag)|enanti|absolute_config',k,re.I)] if isinstance(meta,dict) else []
 return dict(status='not_applicable',reason='no_audited_true_stereocenter_labels' if not keys and not nested else 'stereochemistry_fields_require_separate_label_adapter',
  labeled_centers=0,evaluated_centers=0,preserved_centers=None,violated_centers=None,label_fields=keys,metadata_label_fields=nested,derived_from_arbitrary_tetrahedron_sign=False)

def evaluate_true_condition(sample,record,frac,lattice):
 """Only call after the pool's target, condition and atom-image identity bind."""
 funcs={
  'aligned_lattice':lambda:aligned_lattice(sample['lattice'],lattice),
  'complete_periodic_match':lambda:periodic_structure_match(sample['raw_frac'],sample['lattice'],sample['atom_z'],frac,lattice,sample['atom_z']),
  'covalent_geometry':lambda:covalent_geometry(sample,frac,lattice),
  'periodic_nonbonded_collision':lambda:periodic_collisions(sample,frac,lattice),
  'spacegroup_wyckoff_fidelity':lambda:symmetry_and_sites(sample,record,frac,lattice)}
 result={}
 for name,fn in funcs.items():
  try:result[name]=fn()
  except (ValueError,FloatingPointError,np.linalg.LinAlgError,RuntimeError,TypeError,OverflowError) as exc:
   result[name]=dict(status='failed',reason=type(exc).__name__+': '+str(exc))
 result['chirality']=chirality_applicability(record)
 return dict(protocol=PROTOCOL,metrics=result,reference_used_only_for_evaluation=True)
