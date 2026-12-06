"""Unit tests of the training-row helpers (promat.data)."""
from collections import Counter

import pytest

from promat import data, formatb

# A Materials Project summary record reduced to the fields the helpers read (test input).
RECORD = {"material_id": "test-NaCl", "chemsys": "Cl-Na", "elements": ["Cl", "Na"],
          "symmetry": {"symbol": "Fm-3m", "number": 225}, "band_gap": 5.0, "density": 2.2}


@pytest.fixture
def nacl():
    core = pytest.importorskip("pymatgen.core")
    return core.Structure.from_spacegroup("Fm-3m", core.Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def chemsys_in(fold):
    """A chemical-system label that the hash split puts in the given fold."""
    return next(c for c in (f"Cl-Na-{i}" for i in range(10000)) if data.fold_of(c) == fold)


def flat(rows):
    return [x for row in rows for x in row]


def test_fold_of_is_deterministic():
    assert data.fold_of("S-Sr-Zr") == data.fold_of("S-Sr-Zr")
    assert data.fold_of("S-Sr-Zr") in {"test", "val", "train"}


def test_folds_follow_the_5_5_90_split():
    counts = Counter(data.fold_of(f"El{i}-X") for i in range(20000))
    assert counts["test"] / 20000 == pytest.approx(0.05, abs=0.01)
    assert counts["val"] / 20000 == pytest.approx(0.05, abs=0.01)
    assert counts["train"] / 20000 == pytest.approx(0.90, abs=0.01)


def test_rows_hold_the_prompt_and_an_answer_that_decodes(nacl):
    for row in data.rows_for(RECORD, nacl):
        user, assistant = row["messages"]
        assert (user["role"], assistant["role"]) == ("user", "assistant")
        assert "Space group Fm-3m (number 225)." in user["content"]
        assert user["content"].endswith(data.ASK)
        d = formatb.decode(assistant["content"])
        assert d["species"] == [site.specie.symbol for site in nacl]
        assert d["abc"] == pytest.approx(list(nacl.lattice.abc), abs=0.005)
        assert d["angles"] == pytest.approx(list(nacl.lattice.angles), abs=0.05)


def test_rows_are_reproducible(nacl):
    assert data.rows_for(RECORD, nacl) == data.rows_for(RECORD, nacl)


def test_training_material_gives_two_copies_shifted_by_one_translation(nacl):
    rows = data.rows_for({**RECORD, "chemsys": chemsys_in("train")}, nacl)
    assert len(rows) == data.TRAIN_COPIES == 2
    a, b = (formatb.decode(r["messages"][1]["content"]) for r in rows)
    assert a["abc"] == b["abc"] and a["species"] == b["species"]
    assert a["frac_coords"] != b["frac_coords"]
    shifts = [[(x - y) % 1.0 for x, y in zip(p, q)] for p, q in zip(a["frac_coords"], b["frac_coords"])]
    for shift in shifts[1:]:
        for u, v in zip(shift, shifts[0]):
            assert min(abs(u - v), 1 - abs(u - v)) < 0.0025  # rounding of the written coordinates


@pytest.mark.parametrize("fold", ["val", "test"])
def test_validation_and_test_materials_give_one_unshifted_row(nacl, fold):
    rows = data.rows_for({**RECORD, "chemsys": chemsys_in(fold)}, nacl)
    assert len(rows) == 1 and rows[0]["fold"] == fold
    d = formatb.decode(rows[0]["messages"][1]["content"])
    assert flat(d["frac_coords"]) == pytest.approx(flat(site.frac_coords for site in nacl), abs=0.0005)
