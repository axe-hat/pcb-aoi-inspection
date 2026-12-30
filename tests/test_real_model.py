"""The README's commands with real Ultralytics training. Slow and needs a download of
yolov8n.pt, so it only runs with PCB_REAL_E2E=1 (CI does this in its own job)."""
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
    dataset.main(["--out", "dataset", "--count", "120"])
    train.main(["--data", "dataset/data.yaml", "--epochs", "12", "--imgsz", "256", "--device", "cpu"])

    weights = Path("runs/aoi/weights/best.pt")
    assert weights.is_file() and Path("runs/aoi/metrics.json").is_file()

    report = evaluation.main(["--model", str(weights), "--data", "dataset/data.yaml", "--tune"])
    assert report["boards"] == 12
    summary = inspector.main(["--model", str(weights), "--batch", "dataset/images/test",
                              "--conf", str(report["conf"])])
    assert summary["total"] == 12 and summary["error"] == 0
    # Both commands judge the same boards with the same threshold.
    assert summary["fail"] == report["defective"] - report["escapes"] + report["false_rejects"]
    # A short run on a few boards is no benchmark, but it must have learned something.
    assert report["escape_rate"] <= 0.5 and report["false_reject_rate"] <= 0.5
