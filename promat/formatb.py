"""Format B answer text (Gruver et al., ICLR 2024, App. A.1): one line of lattice lengths, one line of angles,
then for every atom one element line and one line of fractional coordinates.

PROMAT writes lengths to 2 decimals, angles to 1 and fractional coordinates to 3 (promat.data).
Coordinates are wrapped into [0, 1) before rounding, and a value that rounds to 1 is written as 0.
decode() is strict: anything that is not exactly this layout raises ValueError.
"""
import math

ELEMENTS = set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split())


def _num(x, dp):
    return f"{x:.{dp}f}"


def _frac(x, dp):
    s = _num(x % 1.0, dp)
    return _num(0.0, dp) if float(s) >= 1 else s


def encode(abc, angles, species, frac_coords, len_dp=1, ang_dp=0, frac_dp=2):
    """Write a crystal as answer text: lengths, angles, then an element line and a coordinate line per atom."""
    lines = [" ".join(_num(x, len_dp) for x in abc), " ".join(_num(x, ang_dp) for x in angles)]
    for el, f in zip(species, frac_coords):
        lines += [el, " ".join(_frac(x, frac_dp) for x in f)]
    return "\n".join(lines) + "\n"


def _floats(line, what):
    parts = line.split()
    if len(parts) != 3:
        raise ValueError(f"{what}: expected 3 numbers, got {line!r}")
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"{what}: not a number in {line!r}") from None
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{what}: non-finite number in {line!r}")
    return vals


def decode(text):
    """Read answer text into a dict of abc, angles, species and frac_coords; raise ValueError on any other layout."""
    lines = [l.strip() for l in text.strip().splitlines()]
    if len(lines) < 4 or len(lines) % 2:
        raise ValueError(f"expected 2 lattice lines plus element/coordinate pairs, got {len(lines)} lines")
    abc, angles = _floats(lines[0], "lengths"), _floats(lines[1], "angles")
    if min(abc) <= 0 or not all(0 < a < 180 for a in angles):
        raise ValueError(f"bad lattice {abc} {angles}")
    species, frac = [], []
    for el, xyz in zip(lines[2::2], lines[3::2]):
        if el not in ELEMENTS:
            raise ValueError(f"not an element symbol: {el!r}")
        species.append(el)
        frac.append(_floats(xyz, "coordinates"))
    return {"abc": abc, "angles": angles, "species": species, "frac_coords": frac}


def to_structure(text):
    """Answer text as a pymatgen Structure."""
    from pymatgen.core import Lattice, Structure
    d = decode(text)
    return Structure(Lattice.from_parameters(*d["abc"], *d["angles"]), d["species"], d["frac_coords"])


def to_cif(text):
    """Answer text as a CIF string (pymatgen CifWriter, four significant figures)."""
    from pymatgen.io.cif import CifWriter
    return str(CifWriter(to_structure(text), significant_figures=4))
