import argparse
import json
import sys
import types
from pathlib import Path

import pytest
import yaml

from pcb_aoi.settings import parse_with_config
from pcb_aoi.synth import dataset
from pcb_aoi.train import train as train_module

DEFAULTS = Path(__file__).parents[1] / "configs" / "default.yaml"


def _parser():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--data", required=True)
    return p


def _write(tmp_path, data) -> str:
    path = tmp_path / "c.yaml"
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data), encoding="utf-8")
    return str(path)


def test_file_sets_defaults_and_flags_win(tmp_path):
    cfg = _write(tmp_path, {"train": {"epochs": 3, "data": "a.yaml"}})
    args = parse_with_config(_parser(), "train", ["--config", cfg])
    assert (args.epochs, args.data) == (3, "a.yaml")
    args = parse_with_config(_parser(), "train", ["--config", cfg, "--epochs", "9"])
    assert args.epochs == 9
    assert parse_with_config(_parser(), "train", ["--data", "b"]).epochs == 50


def test_conf_is_not_taken_for_config():
    p = _parser()
    p.add_argument("--conf", type=float)
    args = parse_with_config(p, "inference", ["--data", "x", "--conf", "0.5"])
    assert args.conf == 0.5 and args.config is None


@pytest.mark.parametrize("content,message", [
    ({"train": {"epoch": 3}}, "unknown setting"),
    ({"train": {"epochs": "many"}}, "train.epochs"),
    ({"train": [1, 2]}, "must be a mapping"),
    ("train: [unclosed", "cannot read"),
])
def test_mistakes_in_the_file_are_reported(tmp_path, capsys, content, message):
    with pytest.raises(SystemExit) as exc:
        parse_with_config(_parser(), "train", ["--config", _write(tmp_path, content), "--data", "x"])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_missing_file_is_reported(capsys):
    with pytest.raises(SystemExit):
        parse_with_config(_parser(), "train", ["--config", "nope.yaml", "--data", "x"])
    assert "cannot read" in capsys.readouterr().err


def test_shipped_config_drives_dataset_generation(tmp_path):
    out = tmp_path / "ds"
    dataset.main(["--config", str(DEFAULTS), "--out", str(out), "--count", "10"])
    sizes = [len(list((out / "images" / s).glob("*.png"))) for s in ("train", "val", "test")]
    assert sizes == [8, 1, 1]


def test_generator_cli_reports_bad_values(tmp_path, capsys):
    with pytest.raises(SystemExit):
        dataset.main(["--out", str(tmp_path / "ds"), "--count", "1"])
    assert "too small" in capsys.readouterr().err


def test_training_uses_shipped_config_no_flips_and_scores_the_test_split(tmp_path, monkeypatch, capsys):
    calls = {}

    class FakeYOLO:
        def __init__(self, weights):
            calls["weights"] = weights

        def train(self, **kwargs):
            calls["train"] = kwargs
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            save_dir.mkdir(parents=True)
            return types.SimpleNamespace(save_dir=save_dir)

        def val(self, **kwargs):
            calls["val"] = kwargs
            return types.SimpleNamespace(
                box=types.SimpleNamespace(map50=0.9, map=0.7), speed={"inference": 5.0})

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.chdir(tmp_path)
    train_module.main(["--config", str(DEFAULTS), "--data", "d.yaml", "--epochs", "2"])

    assert calls["weights"] == "yolov8n.pt"
    assert calls["train"]["epochs"] == 2 and calls["train"]["imgsz"] == 512
    assert calls["train"]["fliplr"] == calls["train"]["flipud"] == 0
    # Relative folders end up where the README says, not under runs/detect/.
    assert Path(calls["train"]["project"]) == tmp_path / "runs"
    assert calls["val"]["split"] == "test"
    metrics = json.loads((tmp_path / "runs" / "aoi" / "metrics.json").read_text())
    assert metrics["split"] == "test" and metrics["map50"] == 0.9
    assert json.loads(capsys.readouterr().out) == metrics
