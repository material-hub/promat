"""Screening counts of the generator benchmark.

    python benchmark/score.py                                   the three generators of the paper
    python benchmark/score.py name=answers.jsonl.gz,screening.csv    adds a column for another generator

An answers file has one JSON row per prompt of benchmark/prompts.jsonl.gz with the keys id, valid and
equflash_ehull_eV_atom, and either decoded or answer (the text, decoded here with promat.formatb).
A screening file has one row per structure within 0.05 eV/atom of the EquFlashV2 hull, with the columns of
benchmark/screening_final.csv. The three built-in columns must equal benchmark/results.csv.
"""
import csv
import gzip
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from promat import formatb

STAGES = ["Structures", "Valid", "Within 0.05 eV/atom of the EquFlashV2 hull",
          "Absent from Materials Project, Alex-MP-20 and LeMat-Bulk", "Absent from Alexandria and OQMD as well",
          "Unique", "New compositions on known frameworks", "New polymorphs", "New prototypes",
          "New polymorphs and prototypes", "Chemical formulas of the new polymorphs and prototypes"]
BUILT_IN = {"final_model": ("data/generated_answers.jsonl.gz", "benchmark/screening_final.csv"),
            "sft_checkpoint": ("benchmark/answers_sft.jsonl.gz", "benchmark/screening_sft.csv"),
            "substitution": ("benchmark/answers_substitution.jsonl.gz", "benchmark/screening_substitution.csv")}


def decoded(row):
    if "decoded" in row:
        return row["decoded"]
    try:
        formatb.decode(row["answer"])
        return True
    except Exception:
        return False


def column(answers, screening):
    rows = [json.loads(line) for line in gzip.open(answers, "rt")]
    flow = list(csv.DictReader(open(screening)))
    yes = lambda r, k: r[k] == "True"
    heads = [r for r in flow if yes(r, "unique")]
    new = [r for r in heads if r["class"] != "known framework"]
    within = sum(r["equflash_ehull_eV_atom"] is not None and r["equflash_ehull_eV_atom"] <= 0.05 for r in rows)
    assert within == len(flow), (within, len(flow))
    return [sum(decoded(r) for r in rows), sum(bool(r["valid"]) for r in rows), within,
            sum(yes(r, "absent_mp_alex20_lematbulk") for r in flow), sum(yes(r, "absent_alexandria_oqmd") for r in flow),
            len(heads), sum(r["class"] == "known framework" for r in heads), sum(r["class"] == "new polymorph" for r in new),
            sum(r["class"] == "new prototype" for r in new), len(new), len({r["formula"] for r in new})]


if __name__ == "__main__":
    cols = {name: column(ROOT / a, ROOT / s) for name, (a, s) in BUILT_IN.items()}
    ref = list(csv.DictReader(open(ROOT / "benchmark/results.csv")))
    for name in BUILT_IN:
        assert cols[name] == [int(r[name]) for r in ref], name
    for arg in sys.argv[1:]:
        name, files = arg.split("=")
        cols[name] = column(*files.split(","))
    print("%-58s" % "stage" + "".join("%16s" % n for n in cols))
    for i, stage in enumerate(STAGES):
        print("%-58s" % stage + "".join("%16d" % c[i] for c in cols.values()))
