import json

from pvtrain.report import load_results, results_table


def result(name, map50, **changes):
    base = {
        "name": name,
        "split": "test",
        "map50": map50,
        "map": map50 / 2,
        "params": 4.0,
        "gflops": 12.0,
        "ms": 1.5,
        "imgsz": 640,
        "epochs": 30,
        "ap50": {"hotspot": map50, "weed": 0.1},
    }
    return {**base, **changes}


def test_load_results_reads_every_finished_run(tmp_path):
    for name, value in (("b_run", 0.4), ("a_run", 0.6)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps(result(name, value)))
    (tmp_path / "unfinished").mkdir()  # no result.json
    assert [r["name"] for r in load_results(tmp_path)] == ["a_run", "b_run"]
    assert load_results(tmp_path / "nowhere") == []


def test_table_has_one_column_per_run():
    table = results_table([result("mid", 0.6), result("gate_p2", 0.7, ap50={"hotspot": 0.7}, imgsz=1024)])
    lines = table.splitlines()
    assert lines[0] == "Scored on the test split.\n".strip()
    assert lines[2] == "| class (AP50) | mid | gate_p2 |"
    assert "| hotspot | 0.600 | 0.700 |" in lines
    assert "| weed | 0.100 | 0.000 |" in lines  # a class a run has no AP for counts as 0
    assert "| **mAP50** | **0.600** | **0.700** |" in lines
    assert "| imgsz | 640 | 1024 |" in lines


def test_table_of_nothing():
    assert results_table([]) == "no finished runs\n"
