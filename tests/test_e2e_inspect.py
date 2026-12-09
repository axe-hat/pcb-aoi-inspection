"""End to end: synthetic boards -> inspector CLI -> GPIO -> audit log -> yield report.

The detector is a stand-in that mimics the ultralytics Results API and "sees"
exactly the ground-truth defects written by the generator, so the whole
pipeline after the model runs for real without weights or a GPU.
"""
import json
from pathlib import Path

import pytest

from pcb_aoi import DEFECT_CLASSES
from pcb_aoi.inference import Inspector, collect_images, summarize
from pcb_aoi.inference.inspector import main
from pcb_aoi.synth.dataset import build_dataset


class _T:
    def __init__(self, v):
        self._v = v

    def item(self):
        return self._v

    def tolist(self):
        return list(self._v)


class _Box:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = [_T(cls)], [_T(conf)], [_T(xyxy)]


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class GroundTruthModel:
    """Returns the generator's own labels for an image, as YOLO would."""

    def __init__(self, labels_dir: Path, width: int, height: int, score: float = 0.9):
        self.labels_dir, self.w, self.h, self.score = labels_dir, width, height, score
        self.calls = 0

    def __call__(self, image, conf=0.25, verbose=False):
        self.calls += 1
        boxes = []
        txt = self.labels_dir / (Path(image).stem + ".txt")
        for line in txt.read_text().splitlines():
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * self.w, float(cy) * self.h, float(bw) * self.w, float(bh) * self.h
            if self.score >= conf:
                boxes.append(_Box(int(c), self.score, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
        return [_Result(boxes)]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from PIL import Image
    out = tmp_path_factory.mktemp("ds")
    build_dataset(out, count=20, seed=7)
    images = out / "images" / "train"
    w, h = Image.open(next(images.iterdir())).size
    return out, images, out / "labels" / "train", w, h


def _expected(labels_dir: Path, images):
    fails = sum(1 for p in images if (labels_dir / (p.stem + ".txt")).read_text().strip())
    return len(images), fails


def test_batch_cli_end_to_end(dataset, tmp_path, capsys):
    _, images, labels, w, h = dataset
    paths = collect_images(images)
    total, fails = _expected(labels, paths)
    assert 0 < fails < total, "fixture should hold both clean and defective boards"

    model = GroundTruthModel(labels, w, h)
    audit = tmp_path / "audit.jsonl"
    summary = main(["--model", "unused.pt", "--batch", str(images), "--audit", str(audit)], model=model)

    assert model.calls == total
    assert summary["total"] == total
    assert summary["fail"] == fails and summary["pass"] == total - fails
    assert summary["yield_pct"] == round((total - fails) / total * 100, 2)
    assert str(summary) in capsys.readouterr().out

    entries = [json.loads(l) for l in audit.read_text().splitlines()]
    assert [e["board_id"] for e in entries] == [p.stem for p in paths]
    for e in entries:
        gt = [l for l in (labels / (e["board_id"] + ".txt")).read_text().splitlines() if l.strip()]
        assert e["defect_count"] == len(gt)
        assert e["verdict"] == ("FAIL" if gt else "PASS")
        assert all(d["defect"] in DEFECT_CLASSES for d in e["detections"])
        assert sorted(DEFECT_CLASSES.index(d["defect"]) for d in e["detections"]) == \
            sorted(int(l.split()[0]) for l in gt)
        for d in e["detections"]:
            x1, y1, x2, y2 = d["box"]
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
    assert sum(summary["defects"].values()) == sum(e["defect_count"] for e in entries)


def test_single_image_and_low_scores_pass(dataset, tmp_path):
    _, images, labels, w, h = dataset
    defective = next(p for p in collect_images(images) if (labels / (p.stem + ".txt")).read_text().strip())
    audit = tmp_path / "a.jsonl"

    s = main(["--model", "x", "--image", str(defective), "--audit", str(audit)],
             model=GroundTruthModel(labels, w, h))
    assert s["total"] == 1 and s["fail"] == 1

    weak = GroundTruthModel(labels, w, h, score=0.1)  # below the 0.35 threshold
    res = Inspector(model=weak).inspect(str(defective))
    assert res.verdict == "PASS" and res.detections == []
    assert res.latency_ms >= 0 and res.timestamp


def test_collect_images_any_case_and_ignores_others(tmp_path):
    for name in ("b.PNG", "a.jpg", "c.jpeg", "d.bmp", "notes.txt", "e.gif"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub.png").mkdir()
    assert [p.name for p in collect_images(tmp_path)] == ["a.jpg", "b.PNG", "c.jpeg", "d.bmp"]


@pytest.mark.parametrize("args", [
    [],
    ["--batch", "{empty}"],
    ["--batch", "{missing}"],
    ["--image", "{missing}/x.png"],
])
def test_cli_rejects_bad_input_before_loading_model(tmp_path, args):
    (tmp_path / "empty").mkdir()
    args = [a.format(empty=tmp_path / "empty", missing=tmp_path / "nope") for a in args]

    class Boom:
        def __call__(self, *a, **k):
            raise AssertionError("model must not run")

    with pytest.raises(SystemExit) as exc:
        main(["--model", "x", "--audit", str(tmp_path / "a.jsonl"), *args], model=Boom())
    assert exc.value.code == 2
    assert not (tmp_path / "a.jsonl").exists()


def test_inspector_needs_a_model():
    with pytest.raises(ValueError):
        Inspector()


def test_summarize_missing_log_is_empty_report(tmp_path):
    assert summarize(tmp_path / "none.jsonl") == {
        "total": 0, "pass": 0, "fail": 0, "yield_pct": 0.0, "avg_latency_ms": 0.0, "defects": {},
    }
