"""The released data reproduce the counts of the paper and every listed file is present."""
import csv
import gzip
import json
from pathlib import Path

import pytest

from promat import formatb

DATA = Path(__file__).resolve().parents[1] / "data"


def read_csv(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def answers():
    with gzip.open(DATA / "generated_answers.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def decodes(text):
    try:
        formatb.decode(text)
        return True
    except ValueError:
        return False


def near_hull(row):
    e = row["equflash_ehull_eV_atom"]
    return row["valid"] is True and e is not None and e <= 0.05


def test_screening_counts_of_the_paper(answers):
    counts = [len(answers),
              sum(decodes(r["answer"]) for r in answers),
              sum(r["valid"] is True for r in answers),
              sum(near_hull(r) for r in answers),
              sum(r["new_354"] is True for r in answers)]
    assert counts == [21568, 21539, 14928, 1805, 354]


def test_answer_ids_are_unique(answers):
    ids = [r["id"] for r in answers]
    assert len(ids) == len(set(ids))


def test_the_354_new_structures(answers):
    rows = read_csv("new_354.csv")
    assert len(rows) == 354
    assert {r["id"] for r in rows} == {a["id"] for a in answers if a["new_354"] is True}
    assert all(near_hull(a) for a in answers if a["new_354"] is True)
    for r in rows:
        assert (DATA / r["cif"]).is_file(), r["cif"]
        assert float(r["equflash_ehull_eV_atom"]) <= 0.05


def test_the_354_cif_files_hold_the_listed_crystals():
    core = pytest.importorskip("pymatgen.core")
    for r in read_csv("new_354.csv"):
        s = core.Structure.from_file(DATA / r["cif"])
        assert len(s) == int(r["natoms"]), r["id"]


def test_candidates_screening_rule_and_hse06_gaps():
    rows = read_csv("candidates_23.csv")
    assert len(rows) == 23
    assert all((DATA / r["cif"]).is_file() for r in rows)
    passing = [r for r in rows if r["passes_screening_rule"] == "True"]
    assert len(passing) == 6
    for r in passing:
        assert 0.4 <= float(r["pbesol_gap_eV"]) <= 1.0
        assert float(r["pbesol_ehull_eV_atom"]) <= 0.1
        assert 1.1 < float(r["hse06_gap_eV"]) < 2.0
    assert all(r["hse06_gap_eV"] == "" for r in rows if r["passes_screening_rule"] != "True")


def test_three_absorbers_are_dynamically_stable():
    rows = read_csv("phonons_pbesol_6.csv")
    assert len(rows) == 6
    assert sorted(r["formula"] for r in rows if r["dynamically_stable"] == "True") == ["BaCu2SnS4", "BaZrAg2Se4", "SrZrS3"]
    assert all(r["born_stable"] == "True" for r in read_csv("elastic_3.csv"))
