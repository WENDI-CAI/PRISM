"""Element normalization, isotopes and bonding radii for preprocessing."""

from __future__ import annotations

import re
from functools import lru_cache

# Dummy / pseudo-atom symbols used by refinement programs and databases.
DUMMY_SYMBOLS = {"Q", "X", "XX", "DU", "DUM", "LP", "CG", "CEN", "M", "ZZ", "QQ"}

# Isotopes that appear as separate "elements" in CIFs.
ISOTOPE_SYMBOLS = {"D": ("H", 2), "T": ("H", 3)}

# CSD default bond radii (ConQuest "covalent radius"); used when a CIF does
# not provide ``_atom_type_radius_bond``. CSD connectivity uses
# d < r_i + r_j + 0.4 Å.
CSD_BOND_RADII = {
    "H": 0.23, "D": 0.23, "B": 0.83, "C": 0.68, "N": 0.68, "O": 0.68, "F": 0.64,
    "Si": 1.20, "P": 1.05, "S": 1.02, "Cl": 0.99, "As": 1.21, "Se": 1.22,
    "Br": 1.21, "Te": 1.47, "I": 1.40, "Li": 1.28, "Be": 0.96, "Na": 1.66,
    "Mg": 1.41, "Al": 1.21, "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60,
    "V": 1.53, "Cr": 1.39, "Mn": 1.61, "Fe": 1.52, "Co": 1.26, "Ni": 1.24,
    "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.17, "Rb": 2.20, "Sr": 1.95,
    "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46,
    "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39,
    "Sb": 1.39, "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03,
    "Nd": 2.01, "Pm": 1.99, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96, "Tb": 1.94,
    "Dy": 1.92, "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87, "Lu": 1.87,
    "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41,
    "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48,
    "Po": 1.40, "Th": 2.06, "Pa": 2.00, "U": 1.96, "Np": 1.90, "Pu": 1.87,
    "Am": 1.80,
}

_CHARGE_SUFFIX = re.compile(r"^([A-Za-z]{1,2})(\d*[+-]|[+-]\d*)?$")
_LABEL_PREFIX = re.compile(r"^([A-Z][a-z]?)")


@lru_cache(maxsize=None)
def _gemmi_element(symbol: str):
    import gemmi

    element = gemmi.Element(symbol)
    return element


def is_valid_symbol(symbol: str) -> bool:
    try:
        return _gemmi_element(symbol).atomic_number > 0
    except Exception:
        return False


def normalize_symbol(type_symbol: str, label: str = "") -> tuple[str | None, int, str]:
    """Return ``(element, mass_number_or_0, status)``.

 status is ``ok``, ``isotope``, ``dummy`` or ``unknown``. Charges such as
 ``Fe3+``/``O2-`` are stripped; ``D``/``T`` map to H with a mass number.
 """

    raw = (type_symbol or "").strip().strip("'\"")
    match = _CHARGE_SUFFIX.match(raw)
    core = match.group(1) if match else re.sub(r"[^A-Za-z]", "", raw)[:2]
    core = core[:1].upper() + core[1:].lower() if core else ""
    if core.upper() in DUMMY_SYMBOLS:
        return None, 0, "dummy"
    if core in ISOTOPE_SYMBOLS:
        element, mass = ISOTOPE_SYMBOLS[core]
        return element, mass, "isotope"
    if core and is_valid_symbol(core):
        return core, 0, "ok"
 # retry with one letter (e.g. "CA" label-derived symbols, "C1")
    if core[:1] and is_valid_symbol(core[:1]):
        return core[:1], 0, "ok"
    label_match = _LABEL_PREFIX.match(label or "")
    if label_match:
        guess = label_match.group(1)
        if guess.upper() in DUMMY_SYMBOLS:
            return None, 0, "dummy"
        if guess in ISOTOPE_SYMBOLS:
            element, mass = ISOTOPE_SYMBOLS[guess]
            return element, mass, "isotope"
        if is_valid_symbol(guess):
            return guess, 0, "ok"
    return None, 0, "unknown"


def atomic_number(symbol: str) -> int:
    return int(_gemmi_element(symbol).atomic_number)


def symbol_of(z: int) -> str:
    import gemmi

    return gemmi.Element(int(z)).name


def bond_radius(symbol: str, overrides: dict[str, float] | None = None) -> float:
    if overrides and symbol in overrides:
        return float(overrides[symbol])
    if symbol in CSD_BOND_RADII:
        return CSD_BOND_RADII[symbol]
    return max(0.3, float(_gemmi_element(symbol).covalent_r) - 0.08)


def vdw_radius(symbol: str) -> float:
    value = float(_gemmi_element(symbol).vdw_r)
    return value if value > 0 else 2.0


METALLOIDS_NONMETALS = {
    "H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge",
    "As", "Se", "Br", "Kr", "Sb", "Te", "I", "Xe", "At", "Rn",
}


def is_metal(symbol: str) -> bool:
    return symbol not in METALLOIDS_NONMETALS


HALOGENS = {"F", "Cl", "Br", "I"}
ORGANIC_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se"}
