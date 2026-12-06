"""Unit tests of the crystal text format (promat.formatb)."""
import pytest

from promat import formatb

# Answer polymorph_02726 of data/generated_answers.jsonl.gz: Cmcm SrZrS3 as written by the model.
SRZRS3 = """6.69 6.69 9.98
90.0 90.0 145.6
Sr
0.766 0.292 0.065
Sr
0.271 0.787 0.565
Zr
0.519 0.539 0.315
Zr
0.519 0.539 0.815
S
0.162 0.896 0.218
S
0.875 0.183 0.412
S
0.162 0.896 0.912
S
0.875 0.183 0.718
S
0.443 0.615 0.065
S
0.594 0.464 0.565
"""


def flat(rows):
    return [x for row in rows for x in row]


def test_encode_writes_lattice_lines_then_one_pair_per_atom():
    text = formatb.encode([5.64, 5.64, 5.64], [90, 90, 90], ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], 2, 1, 3)
    assert text == "5.64 5.64 5.64\n90.0 90.0 90.0\nNa\n0.000 0.000 0.000\nCl\n0.500 0.500 0.500\n"


@pytest.mark.parametrize("x, written", [(-0.25, "0.750"), (1.25, "0.250"), (1.0, "0.000"), (0.9996, "0.000"), (0.0004, "0.000")])
def test_encode_wraps_fractional_coordinates_into_the_cell(x, written):
    text = formatb.encode([4.0, 4.0, 4.0], [90, 90, 90], ["Si"], [[x, 0.5, 0.5]], 2, 1, 3)
    assert text.splitlines()[3] == f"{written} 0.500 0.500"


def test_decode_inverts_encode_within_the_written_precision():
    abc, angles = [3.1890, 3.1890, 5.1850], [90.0, 90.0, 120.0]  # wurtzite GaN
    species = ["Ga", "Ga", "N", "N"]
    frac = [[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.5], [1 / 3, 2 / 3, 0.377], [2 / 3, 1 / 3, 0.877]]
    d = formatb.decode(formatb.encode(abc, angles, species, frac, 2, 1, 3))
    assert d["species"] == species
    assert d["abc"] == pytest.approx(abc, abs=0.005)
    assert d["angles"] == pytest.approx(angles, abs=0.05)
    assert flat(d["frac_coords"]) == pytest.approx(flat(frac), abs=0.0005)


def test_decode_reads_a_generated_answer():
    d = formatb.decode(SRZRS3)
    assert d["abc"] == [6.69, 6.69, 9.98]
    assert d["angles"] == [90.0, 90.0, 145.6]
    assert [d["species"].count(el) for el in ("Sr", "Zr", "S")] == [2, 2, 6]
    assert d["frac_coords"][0] == [0.766, 0.292, 0.065]


LATTICE = "6.69 6.69 9.98\n90.0 90.0 145.6\n"
MALFORMED = {
    "only the lattice": LATTICE,
    "odd number of lines": LATTICE + "Sr\n0.1 0.2 0.3\nZr\n",
    "two lengths": "6.69 6.69\n90.0 90.0 145.6\nSr\n0.1 0.2 0.3\n",
    "text in a number": "6.69 6.69 a\n90.0 90.0 145.6\nSr\n0.1 0.2 0.3\n",
    "nan length": "6.69 6.69 nan\n90.0 90.0 145.6\nSr\n0.1 0.2 0.3\n",
    "zero length": "0.00 6.69 9.98\n90.0 90.0 145.6\nSr\n0.1 0.2 0.3\n",
    "flat angle": "6.69 6.69 9.98\n90.0 90.0 180.0\nSr\n0.1 0.2 0.3\n",
    "unknown element": LATTICE + "Xx\n0.1 0.2 0.3\n",
    "missing coordinate": LATTICE + "Sr\n0.1 0.2\n",
}


@pytest.mark.parametrize("text", MALFORMED.values(), ids=MALFORMED.keys())
def test_decode_rejects_malformed_answers(text):
    with pytest.raises(ValueError):
        formatb.decode(text)


def test_to_structure_builds_the_written_cell():
    pytest.importorskip("pymatgen")
    s = formatb.to_structure(SRZRS3)
    assert s.composition.reduced_formula == "SrZrS3"
    assert len(s) == 10
    assert s.volume == pytest.approx(6.69 * 6.69 * 9.98 * 0.564967, rel=1e-4)  # a b c sin(gamma), alpha = beta = 90


def test_to_cif_reads_back_as_the_same_crystal():
    core = pytest.importorskip("pymatgen.core")
    s = core.Structure.from_str(formatb.to_cif(SRZRS3), fmt="cif")
    assert s.composition.reduced_formula == "SrZrS3"
    assert s.lattice.abc == pytest.approx((6.69, 6.69, 9.98), abs=1e-3)
