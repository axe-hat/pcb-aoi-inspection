import json

import numpy as np
import pytest
from conftest import GroundTruthModel
from PIL import Image

from pcb_aoi.evaluation import CONDITIONS, Board, iou, main, pick_threshold, run_split, score, wilson
from pcb_aoi.inference.inspector import Detection, Inspector
from pcb_aoi.synth.dataset import build_dataset

BOX = (10, 10, 50, 50)


def board(name, truth=(), dets=()):
    return Board(name, [(t, BOX) for t in truth],
                 [Detection(n, c, box) for n, c, box in dets])


def test_iou():
    assert iou(BOX, BOX) == 1
    assert iou(BOX, (60, 60, 70, 70)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_board_rates_and_defect_scores():
    boards = [
        board("caught", ["solder_bridge"], [("solder_bridge", 0.9, BOX)]),
        board("escaped", ["solder_bridge"], [("solder_bridge", 0.2, BOX)]),
        board("wrong_kind", ["solder_bridge"], [("wrong_polarity", 0.9, BOX)]),
        board("good"),
        board("rejected", [], [("solder_bridge", 0.6, BOX)]),
    ]
    s = score(boards, 0.35)
    assert (s["escapes"], s["escape_rate"]) == (1, round(1 / 3, 4))
    assert (s["false_rejects"], s["false_reject_rate"]) == (1, 0.5)
    assert s["escaped_boards"] == ["escaped"] and s["falsely_rejected_boards"] == ["rejected"]
    # The board was stopped, but for the wrong reason: that counts against the defect scores.
    assert s["defects"]["solder_bridge"] == {
        "precision": 0.5, "recall": round(1 / 3, 4), "tp": 1, "fp": 1, "fn": 2}
    assert s["defects"]["wrong_polarity"] == {
        "precision": 0.0, "recall": None, "tp": 0, "fp": 1, "fn": 0}


def test_one_defect_found_twice_is_one_hit_and_one_false_alarm():
    s = score([board("b", ["solder_bridge"],
                     [("solder_bridge", 0.9, BOX), ("solder_bridge", 0.8, BOX)])], 0.35)
    assert (s["defects"]["solder_bridge"]["tp"], s["defects"]["solder_bridge"]["fp"]) == (1, 1)


def test_rates_are_undefined_without_boards_of_that_kind():
    assert score([board("good")], 0.35)["escape_rate"] is None
    assert score([board("bad", ["solder_bridge"])], 0.35)["false_reject_rate"] is None


def test_threshold_prefers_no_escapes_then_sits_in_the_middle():
    boards = [board("bad", ["solder_bridge"], [("solder_bridge", 0.72, BOX)]),
              board("good", [], [("solder_bridge", 0.31, BOX)])]
    assert pick_threshold(boards) == 0.55  # 0.35 ... 0.70 all make no mistake
    # One escape outweighs a few false rejects ...
    boards.append(board("faint", ["solder_bridge"], [("solder_bridge", 0.12, BOX)]))
    assert pick_threshold(boards) <= 0.1
    # ... but not any number of them, or a weak model would be told to reject everything.
    boards += [board(f"good{i}", [], [("solder_bridge", 0.31, BOX)]) for i in range(15)]
    assert pick_threshold(boards) == 0.55
    assert pick_threshold(boards, escape_cost=100) <= 0.1


def test_interval_shows_how_little_a_small_test_set_proves():
    assert wilson(0, 26) == [0.0, 0.1287]
    assert wilson(0, 1000)[1] < 0.004
    assert wilson(0, 0) is None


def test_conditions_keep_the_picture_usable():
    img = Image.fromarray(np.random.default_rng(0).integers(60, 180, (64, 64, 3), dtype=np.uint8))
    for name, change in CONDITIONS.items():
        out = change(img)
        assert out.size == img.size and out.mode == "RGB", name
        assert not np.array_equal(np.array(out), np.array(img)), name


class SplitModel:
    """Ground truth for whichever split the image is in."""

    def __init__(self, root, score=0.9):
        self.models = {s: GroundTruthModel(root / "labels" / s, 512, 512, score)
                       for s in ("train", "val", "test")}

    def __call__(self, image, conf=0.25, verbose=False):
        from pathlib import Path
        return self.models[Path(image).parent.name](image, conf=conf, verbose=verbose)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval")
    return root, str(build_dataset(root, count=30, split=(0.2, 0.4, 0.4), seed=3))


def test_cli_perfect_model_has_no_mistakes(data, tmp_path, capsys):
    root, data_yaml = data
    out = tmp_path / "eval.json"
    report = main(["--model", "x", "--data", data_yaml, "--tune", "--out", str(out),
                   "--max-escape-rate", "0"], model=SplitModel(root))
    assert report["escapes"] == report["false_rejects"] == 0
    assert report["boards"] == 12 and report["tuned_on"] == "val" and report["split"] == "test"
    assert all(d["precision"] == d["recall"] == 1 for d in report["defects"].values())
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out) == report


def test_cli_gate_fails_when_defects_get_through(data):
    root, data_yaml = data
    with pytest.raises(SystemExit) as exc:
        main(["--model", "x", "--data", data_yaml, "--max-escape-rate", "0.1"],
             model=SplitModel(root, score=0.2))
    assert exc.value.code == 1


def test_moved_dataset_still_loads(data, tmp_path):
    import shutil
    root, _ = data
    moved = tmp_path / "moved"
    shutil.copytree(root, moved)
    text = (moved / "data.yaml").read_text().replace(root.name, "gone")
    (moved / "data.yaml").write_text(text)
    boards = run_split(Inspector(model=SplitModel(moved)), moved / "data.yaml", "test")
    assert len(boards) == 12


@pytest.mark.parametrize("extra,message", [
    (["--tune", "--split", "val"], "another split"),
    (["--data", "nope.yaml"], "dataset not found"),
])
def test_cli_mistakes_are_reported(data, capsys, extra, message):
    root, data_yaml = data
    with pytest.raises(SystemExit) as exc:
        main(["--model", "x", "--data", data_yaml, *extra], model=SplitModel(root))
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_missing_label_file_is_an_error_not_a_good_board(tmp_path):
    data_yaml = build_dataset(tmp_path, count=10)
    next((tmp_path / "labels" / "test").glob("*.txt")).unlink()
    with pytest.raises(ValueError, match="no label file"):
        run_split(Inspector(model=SplitModel(tmp_path)), data_yaml, "test")
