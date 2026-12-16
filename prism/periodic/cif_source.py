"""Tolerant CIF block reader producing a source-neutral :class:`RawCrystal`.

The reader preserves every piece of information that later repair stages may
need (labels, occupancies, disorder groups, CIF bonds with symmetry codes,
formula/moiety strings, bond radii) and never discards a record itself; it
only records what is missing so the repair pipeline can decide.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

import numpy as np

_NUM = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:\(\d+\))?$")


def cif_number(text: str | None) -> float | None:
    """Parse ``'0.1234(5)'`` -> 0.1234; ``'?'``/``'.'``/garbage -> None."""

    if text is None:
        return None
    text = text.strip().strip("'\"")
    if text in ("", "?", "."):
        return None
    match = _NUM.match(text)
    if match is None:
        return None
    return float(match.group(1))


@dataclass
class RawSite:
    label: str
    type_symbol: str
    frac: np.ndarray | None  # [3] or None when coordinates are missing
    occupancy: float | None = None
    disorder_assembly: str | None = None
    disorder_group: str | None = None
    calc_flag: str | None = None
    multiplicity: int | None = None  # _atom_site_symmetry_multiplicity if given
    uiso: float | None = None
    formal_charge: int | None = None
    formal_charge_source: str | None = None
    attached_hydrogens: int | None = None  # H without explicit coordinates; missing is unknown


@dataclass
class RawBond:
    label1: str
    label2: str
    symm1: str
    symm2: str
    distance: float | None
    bond_type: str | None = None
    bond_type_source: str | None = None


@dataclass
class RawCrystal:
    source: str
    source_id: str
    cell: np.ndarray | None  # a, b, c, alpha, beta, gamma
    xyz_ops: list[str]
    hall: str | None
    hm: str | None
    sg_number: int | None
    sites: list[RawSite]
    bonds: list[RawBond]
    bond_radii: dict[str, float] = field(default_factory=dict)
    formula_sum: str | None = None
    formula_moiety: str | None = None
    z: float | None = None
    name: str | None = None
    temperature: float | None = None
    r_factor: float | None = None
    radiation_probe: str | None = None
    has_cartesian_only: bool = False
    meta: dict = field(default_factory=dict)


def _first(block, *tags):
    for tag in tags:
        value = block.find_value(tag)
        if value is not None:
            import gemmi

            value = gemmi.cif.as_string(value)
            if value not in ("?", "."):
                return value.strip()
    return None


def _loop_columns(block, prefix: str, names: list[str]):
    """Return ``{name: list[str]}`` for the columns of a loop that exist."""

    import gemmi

    out: dict[str, list[str]] = {}
    for name in names:
        col = block.find_values(prefix + name)
        if col is not None and len(col) > 0:
            out[name] = [gemmi.cif.as_string(v) for v in col]
    return out


_ATOM_COLUMNS = [
    "label",
    "type_symbol",
    "fract_x",
    "fract_y",
    "fract_z",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "disorder_assembly",
    "disorder_group",
    "calc_flag",
    "symmetry_multiplicity",
    "site_symmetry_multiplicity",
    "U_iso_or_equiv",
    "formal_charge",
    "pdbx_formal_charge",
    "chemical_conn_number",
    "attached_hydrogens",
]


def read_block(block, source: str, source_id: str | None = None) -> RawCrystal:
    import gemmi

    cell = None
    lengths = [cif_number(_first(block, f"_cell_length_{k}")) for k in "abc"]
    angles = [cif_number(_first(block, f"_cell_angle_{k}")) for k in ("alpha", "beta", "gamma")]
    if all(v is not None for v in lengths):
        angles = [90.0 if v is None else v for v in angles]
        cell = np.array(lengths + angles, dtype=np.float64)

    ops = block.find_values("_symmetry_equiv_pos_as_xyz")
    if ops is None or len(ops) == 0:
        ops = block.find_values("_space_group_symop_operation_xyz")
    xyz_ops = [gemmi.cif.as_string(o) for o in ops] if ops is not None else []

    number_text = _first(block, "_space_group_IT_number", "_symmetry_Int_Tables_number")
    number = int(cif_number(number_text)) if cif_number(number_text) else None

    cols = _loop_columns(block, "_atom_site_", _ATOM_COLUMNS)
    from prism.periodic.chemical_features import parse_formal_charge
    conn = _loop_columns(block,"_chemical_conn_atom_",["number","charge"])
    conn_charge = {}
    if "number" in conn and "charge" in conn:
        for number,value in zip(conn["number"],conn["charge"]):
            charge=parse_formal_charge(value)
            if number in conn_charge and conn_charge[number]!=charge:
                conn_charge[number]=None
            else:conn_charge[number]=charge
 # The IUCr item belongs to the atom-site label loop. Never join an
 # unrelated table by row order or apply the dictionary's default to '?'.
    attached_column = block.find_values("_atom_site_attached_hydrogens")
    attached_loop = attached_column.get_loop() if attached_column is not None and len(attached_column) else None
    attached_bound = bool(attached_loop is not None and "_atom_site_label" in attached_loop.tags
                          and len(cols.get("attached_hydrogens", [])) == len(cols.get("label", [])))
    attached_present = "attached_hydrogens" in cols
    if not attached_bound:
        cols.pop("attached_hydrogens", None)
    n = max((len(v) for v in cols.values()), default=0)
    sites: list[RawSite] = []
    cartesian_only = "fract_x" not in cols and "Cartn_x" in cols
    for i in range(n):

        def col(name, i=i):
            values = cols.get(name)
            return values[i] if values is not None and i < len(values) else None

        label = col("label") or f"X{i + 1}"
        symbol = col("type_symbol") or label
        if not cartesian_only:
            xyz = [cif_number(col(k)) for k in ("fract_x", "fract_y", "fract_z")]
        else:
            xyz = [cif_number(col(k)) for k in ("Cartn_x", "Cartn_y", "Cartn_z")]
        frac = np.array(xyz, dtype=np.float64) if all(v is not None for v in xyz) else None
        mult = cif_number(col("symmetry_multiplicity") or col("site_symmetry_multiplicity"))
        formal_values=[]
        for name in ("formal_charge","pdbx_formal_charge"):
            parsed=parse_formal_charge(col(name))
            if parsed is not None:formal_values.append((parsed,"_atom_site_"+name))
        connection=col("chemical_conn_number")
        if connection in conn_charge and conn_charge[connection] is not None:
            formal_values.append((conn_charge[connection],"_chemical_conn_atom_charge"))
        known_formal=bool(formal_values) and len({v for v,_ in formal_values})==1
        sites.append(
            RawSite(
                label=label,
                type_symbol=symbol,
                frac=frac,
                occupancy=cif_number(col("occupancy")),
                disorder_assembly=_clean_group(col("disorder_assembly")),
                disorder_group=_clean_group(col("disorder_group")),
                calc_flag=col("calc_flag"),
                multiplicity=int(mult) if mult else None,
                uiso=cif_number(col("U_iso_or_equiv")),
                formal_charge=formal_values[0][0] if known_formal else None,
                formal_charge_source=formal_values[0][1] if known_formal else None,
                attached_hydrogens=_attached_hydrogens(col("attached_hydrogens")),
            )
        )

    bcols = _loop_columns(
        block,
        "_geom_bond_",
        ["atom_site_label_1", "atom_site_label_2", "site_symmetry_1", "site_symmetry_2", "distance"],
    )
 # Only use a type/order column in the same labelled bond loop. A
 # separate unkeyed table must not be joined by accidental row order.
    btype=None
    btype_tag=None
    for tag in ("_ccdc_geom_bond_type","_geom_bond_type","_geom_bond_order"):
        column=block.find_values(tag)
        loop=column.get_loop() if column is not None and len(column) else None
        if loop is not None and "_geom_bond_atom_site_label_1" in loop.tags and "_geom_bond_atom_site_label_2" in loop.tags:
            btype=[gemmi.cif.as_string(x) for x in column]
            btype_tag=tag
            break
    bonds: list[RawBond] = []
    if "atom_site_label_1" in bcols and "atom_site_label_2" in bcols:
        m = len(bcols["atom_site_label_1"])
        for i in range(m):
            s1 = (bcols.get("site_symmetry_1") or ["."] * m)[i]
            s2 = (bcols.get("site_symmetry_2") or ["."] * m)[i]
            bonds.append(
                RawBond(
                    label1=bcols["atom_site_label_1"][i],
                    label2=bcols["atom_site_label_2"][i],
                    symm1=s1 if s1 not in ("?", ".") else "1_555",
                    symm2=s2 if s2 not in ("?", ".") else "1_555",
                    distance=cif_number((bcols.get("distance") or [None] * m)[i]),
                    bond_type=btype[i] if btype is not None and i < len(btype) else None,
                    bond_type_source=btype_tag,
                )
            )

    chemical_bonds=_loop_columns(block,"_chemical_conn_bond_",["atom_1","atom_2","type"])
    if all(k in chemical_bonds for k in ("atom_1","atom_2","type")):
        labels_by_number={}
        for label,number in zip(cols.get("label",[]),cols.get("chemical_conn_number",[])):
            labels_by_number.setdefault(number,[]).append(label)
        for a,b,kind in zip(chemical_bonds["atom_1"],chemical_bonds["atom_2"],chemical_bonds["type"]):
            left,right=labels_by_number.get(a,[]),labels_by_number.get(b,[])
            if len(left)==len(right)==1:
                bonds.append(RawBond(left[0],right[0],"1_555","1_555",None,kind,"_chemical_conn_bond_type"))
    radii = {}
    rcols = _loop_columns(block, "_atom_type_", ["symbol", "radius_bond"])
    if "symbol" in rcols and "radius_bond" in rcols:
        for s, r in zip(rcols["symbol"], rcols["radius_bond"]):
            value = cif_number(r)
            if value is not None:
                radii[s] = value

    return RawCrystal(
        source=source,
        source_id=source_id or block.name,
        cell=cell,
        xyz_ops=xyz_ops,
        hall=_first(block, "_space_group_name_Hall", "_symmetry_space_group_name_Hall"),
        hm=_first(block, "_space_group_name_H-M_alt", "_symmetry_space_group_name_H-M"),
        sg_number=number,
        sites=sites,
        bonds=bonds,
        bond_radii=radii,
        formula_sum=_first(block, "_chemical_formula_sum"),
        formula_moiety=_first(block, "_chemical_formula_moiety"),
        z=cif_number(_first(block, "_cell_formula_units_Z")),
        name=_first(block, "_chemical_name_systematic", "_chemical_name_common"),
        temperature=cif_number(_first(block, "_diffrn_ambient_temperature", "_cell_measurement_temperature")),
        r_factor=cif_number(_first(block, "_refine_ls_R_factor_gt", "_refine_ls_R_factor_all")),
        radiation_probe=_first(block, "_diffrn_radiation_probe", "_diffrn_radiation_type"),
        has_cartesian_only=cartesian_only,
        meta={"block": block.name, "csd_code": _first(block, "_database_code_CSD"),
              "attached_hydrogens": {"present": attached_present, "bound_to_atom_loop": attached_bound,
                                     "known_rows": sum(s.attached_hydrogens is not None for s in sites)}},
    )


def _attached_hydrogens(value: str | None) -> int | None:
    """Exact IUCr count 0..8; absent, uncertain and malformed entries stay unknown."""
    text = str(value or "").strip()
    if not re.fullmatch(r"\+?\d+", text):
        return None
    count = int(text)
    return count if 0 <= count <= 8 else None


def _clean_group(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return None if value in ("", ".", "?") else value


def sanitize_cif_text(text: str) -> str:
    """Repair common CIF syntax errors seen in database exports.

 * unquoted multi-word values on single-tag lines (``_tag a b c``)
 * stray non-ASCII / control characters
 """

    out = []
    in_text_field = False
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = "".join(ch if (32 <= ord(ch) < 127 or ch == "\t") else " " for ch in line)
        if line.startswith(";"):
            in_text_field = not in_text_field
            out.append(line)
            continue
        if not in_text_field and line.startswith("_"):
            parts = line.split(None, 1)
            if len(parts) == 2:
                value = parts[1].strip()
                quoted = value[:1] in ("'", '"') and value[-1:] == value[:1] and len(value) > 1
                if not quoted and (" " in value or "\t" in value):
                    if "'" not in value:
                        line = f"{parts[0]} '{value}'"
                    elif '"' not in value:
                        line = f'{parts[0]} "{value}"'
                    else:
                        out.append(parts[0])
                        out.extend([";", value, ";"])
                        continue
        out.append(line)
    return "\n".join(out) + "\n"


def read_cif(path: str, source: str, source_id: str | None = None) -> list[RawCrystal]:
    """Read every data block containing atom sites (multi-block CIFs allowed).

 Falls back to :func:`sanitize_cif_text` when the strict parser fails.
 """

    import gemmi

    try:
        doc = gemmi.cif.read(path)
    except (ValueError, RuntimeError):
        with open(path, errors="replace") as handle:
            text = handle.read()
        try:
            doc = gemmi.cif.read_string(sanitize_cif_text(text))
        except (ValueError, RuntimeError):
            return read_with_pymatgen(path, source, source_id)
    crystals = []
    for block in doc:
        if block.find_values("_atom_site_label") is None and block.find_values("_atom_site_fract_x") is None:
 # keep atom-less blocks so the caller can account for them
            if block.find_value("_cell_length_a") is None:
                continue
        sid = source_id if (source_id and len(doc) == 1) else (f"{source_id}:{block.name}" if source_id else block.name)
        crystals.append(read_block(block, source, sid))
    return crystals


def read_with_pymatgen(path: str, source: str, source_id: str | None = None) -> list[RawCrystal]:
    """Last-resort parser for syntactically broken CIFs.

 pymatgen's tolerant parser yields a symmetry-expanded P1 structure; the
 pipeline then recovers the space group (``detect_symmetry_for_p1``).
 Partially occupied sites keep their majority species and occupancy.
 """

    import warnings

    from pymatgen.io.cif import CifParser

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structures = CifParser(path, occupancy_tolerance=2.0).parse_structures(primitive=False)
    out = []
    for k, structure in enumerate(structures):
        lat = structure.lattice
        sites = []
        for n, site in enumerate(structure):
            species, occupancy = max(site.species.items(), key=lambda kv: kv[1])
            symbol = getattr(species, "symbol", str(species))
            sites.append(RawSite(label=f"{symbol}{n + 1}", type_symbol=symbol, frac=np.asarray(site.frac_coords, dtype=np.float64), occupancy=float(occupancy) if occupancy < 0.999 else None))
        out.append(
            RawCrystal(
                source=source,
                source_id=(source_id or "x") + (f":{k}" if len(structures) > 1 else ""),
                cell=np.array([lat.a, lat.b, lat.c, lat.alpha, lat.beta, lat.gamma]),
                xyz_ops=["x,y,z"],
                hall=None,
                hm=None,
                sg_number=None,
                sites=sites,
                bonds=[],
                meta={"parser": "pymatgen"},
            )
        )
    return out
