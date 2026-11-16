"""Training-row helpers of PROMAT: the chemical-system split, the prompt and the answer, as in the paper's builders."""
import hashlib
import random

from promat.formatb import encode

SFT_FOLDS = (("test", 5), ("val", 5), ("train", 90))
MAX_SITES = 40
MAX_EHULL = 0.1
TRAIN_COPIES = 2
LEN_DP, ANG_DP, FRAC_DP = 2, 1, 3
ASK = ("Answer with the lattice lengths in angstrom and the angles in degrees, "
       "then each atom's element and fractional coordinates, one per line.")


def fold_of(chemsys):
    """sha256('promat-v2-split-1:' + chemsys) mod 100: test < 5, validation < 10, training otherwise."""
    h = int(hashlib.sha256(("promat-v2-split-1:" + chemsys).encode()).hexdigest(), 16) % 100
    edge = 0
    for name, pct in SFT_FOLDS:
        edge += pct
        if h < edge:
            return name


def prompt_for(r, s, rng):
    """r = Materials Project summary record, s = its pymatgen Structure."""
    els = sorted(r["elements"])
    parts = []
    if rng.random() < 0.5:
        parts.append(f"Write a crystal structure with the composition {s.composition.reduced_formula}.")
    else:
        parts.append("Write a crystal structure that contains exactly the elements " + ", ".join(els) + ".")
    parts.append(f"Space group {r['symmetry']['symbol']} (number {r['symmetry']['number']}).")
    if rng.random() < 0.5:
        parts.append(f"{len(s)} atoms in the unit cell.")
    if r.get("band_gap") is not None and rng.random() < 0.4:
        lo = int(r["band_gap"] * 2) / 2
        parts.append(f"Band gap between {lo:.1f} and {lo + 0.5:.1f} eV (Materials Project DFT).")
    if rng.random() < 0.3:
        parts.append(f"Density about {r['density']:.1f} g/cm3.")
    parts.append(ASK)
    return " ".join(parts)


def rows_for(r, s):
    """Training materials give two rows (own prompt, own random translation); validation and test give one."""
    mid, fold = r["material_id"], fold_of(r["chemsys"])
    species = [site.specie.symbol for site in s]
    out = []
    for k in range(TRAIN_COPIES if fold == "train" else 1):
        rng = random.Random(f"promat-v2-formatB-prompt-1:{mid}:{k}")
        shift = [0.0, 0.0, 0.0]
        if fold == "train":
            t = random.Random(f"promat-v2-formatB-shift-1:{mid}:{k}")
            shift = [t.random() for _ in range(3)]
        frac = [[x + d for x, d in zip(site.frac_coords, shift)] for site in s]
        answer = encode(s.lattice.abc, s.lattice.angles, species, frac, LEN_DP, ANG_DP, FRAC_DP)
        out.append({"material_id": mid, "copy": k, "chemsys": r["chemsys"], "fold": fold,
                    "messages": [{"role": "user", "content": prompt_for(r, s, rng)},
                                 {"role": "assistant", "content": answer}]})
    return out
