"""The benchmark files reproduce benchmark/results.csv."""
import csv
import gzip
import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score", ROOT / "benchmark" / "score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_columns_equal_results():
    ref = list(csv.DictReader(open(ROOT / "benchmark" / "results.csv")))
    assert [r["stage"] for r in ref] == score.STAGES
    for name, (answers, screening) in score.BUILT_IN.items():
        assert score.column(ROOT / answers, ROOT / screening) == [int(r[name]) for r in ref]


def test_answers_follow_the_prompts():
    prompts = [json.loads(line) for line in gzip.open(ROOT / "benchmark" / "prompts.jsonl.gz", "rt")]
    assert len(prompts) == 21568
    for answers, _ in score.BUILT_IN.values():
        rows = [json.loads(line) for line in gzip.open(ROOT / answers, "rt")]
        assert [(r["id"], r["seed"]) for r in rows] == [(p["id"], p["seed"]) for p in prompts]
