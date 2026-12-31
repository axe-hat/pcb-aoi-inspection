"""The README's commands with real Ultralytics training. Slow and needs a download of
yolov8n.pt, so it only runs with PCB_REAL_E2E=1 (CI does this in its own job)."""
import json
import os
from pathlib import Path

import pytest

from pcb_aoi import evaluation
from pcb_aoi.inference import inspector
from pcb_aoi.synth import dataset
from pcb_aoi.train import train

pytestmark = pytest.mark.skipif(os.getenv("PCB_REAL_E2E") != "1", reason="set PCB_REAL_E2E=1")


def test_generate_train_evaluate_inspect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset.main(["--out", "dataset", "--count", "300"])
    train.main(["--data", "dataset/data.yaml", "--epochs", "15", "--imgsz", "320",
                "--device", "cpu"])

    weights = Path("runs/aoi/weights/best.pt")
    assert weights.is_file() and Path("runs/aoi/metrics.json").is_file()

    report = evaluation.main(["--model", str(weights), "--data", "dataset/data.yaml", "--tune"])
    assert report["boards"] == 30
    summary = inspector.main(["--model", str(weights), "--batch", "dataset/images/test",
                              "--conf", str(report["conf"])])
    assert summary["total"] == 30 and summary["error"] == 0
    # Both commands judge the same boards with the same threshold.
    assert summary["fail"] == report["defective"] - report["escapes"] + report["false_rejects"]
    # Far too short a run to judge boards well, but the detector must have learned something:
    # mAP50 was 0.56 here when this was written.
    assert json.loads(Path("runs/aoi/metrics.json").read_text())["map50"] > 0.3
