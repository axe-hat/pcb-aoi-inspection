"""Score a detector the way an inspection line is judged: per board, not per box.

mAP says how well boxes are found. A line cares about two other numbers: the
escape rate (defective boards let through) and the false-reject rate (good
boards thrown out). Both depend on the confidence threshold, so this can also
pick one. It is picked on val and reported on test, never on the same boards.

A good score on boards like the training ones says little about a camera that is
mounted slightly differently, so --robustness repeats the test with the pictures
changed in ways a real station would change them.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter

from .inference.inspector import Detection, Inspector, collect_images, decide_verdict
from .settings import parse_with_config

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


@dataclass
class Board:
    name: str
    truth: list[tuple[str, tuple[float, float, float, float]]]  # (defect, box in pixels)
    detections: list[Detection]


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def read_labels(path: Path, width: int, height: int, names: list[str]):
    """Ground truth of one board from its YOLO label file (an empty file is a good board)."""
    truth = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cls, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
            truth.append((names[int(cls)], (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    return truth


def load_dataset(data_yaml: str | Path) -> tuple[Path, dict]:
    """Root folder and contents of a data.yaml."""
    data_yaml = Path(data_yaml)
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data.get("path", "."))
    if not root.is_dir():  # the dataset was moved since it was generated
        root = data_yaml.parent
    return root, data


def _scale(img: Image.Image, gain) -> Image.Image:
    arr = np.asarray(img).astype(np.float32) * gain
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _noise(img: Image.Image, sigma: float) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.default_rng(0).normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# None of these moves a board by enough to change its verdict, so a good detector
# scores the same. They go on top of whatever the dataset already contains.
CONDITIONS = {
    "darker": lambda img: _scale(img, 0.6),
    "brighter": lambda img: _scale(img, 1.4),
    "uneven light": lambda img: _scale(img, np.linspace(0.5, 1.5, img.width)[None, :, None]),
    "out of focus": lambda img: img.filter(ImageFilter.GaussianBlur(1.5)),
    "sensor noise": lambda img: _noise(img, 20),
    "warm light": lambda img: _scale(img, np.array([1.2, 1.0, 0.75])),
    "upside down": lambda img: img.transpose(Image.Transpose.ROTATE_180),
    "quarter turn": lambda img: img.transpose(Image.Transpose.ROTATE_90),
    "rotated 4 degrees": lambda img: img.rotate(4, resample=Image.Resampling.BICUBIC),
}


def run_split(inspector: Inspector, data_yaml: str | Path, split: str, change=None) -> list[Board]:
    """Run the detector over one split, keeping every detection it returns.

    ``change`` alters each picture first. Boxes are then no longer comparable, so only
    the board-level rates of such a run mean anything.
    """
    root, data = load_dataset(data_yaml)
    names = data["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    folder = root / data[split]
    images = collect_images(folder) if folder.is_dir() else []
    if not images:
        raise ValueError(f"no images in the '{split}' split ({folder})")
    boards = []
    for path in images:
        labels = root / data[split].replace("images", "labels", 1) / f"{path.stem}.txt"
        if not labels.is_file():
            raise ValueError(f"no label file for {path.name}: {labels}")
        with Image.open(path) as img:
            width, height = img.size
            picture = change(img.convert("RGB")) if change else str(path)
        boards.append(Board(path.stem, read_labels(labels, width, height, names),
                            inspector.inspect(picture).detections))
    return boards


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def wilson(part: int, whole: int) -> list[float] | None:
    """95% interval of a rate. 0 escapes in 26 boards still allows a true rate of 13%."""
    if not whole:
        return None
    z = 1.96
    p, n = part / whole, whole
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low, high = ((centre + s * margin) / (1 + z * z / n) for s in (-1, 1))
    return [round(max(0.0, low), 4), round(min(1.0, high), 4)]


def score(boards: list[Board], conf: float, min_iou: float = 0.5) -> dict:
    """Board-level and per-defect scores at one confidence threshold."""
    defective = [b for b in boards if b.truth]
    good = [b for b in boards if not b.truth]
    escapes = [b.name for b in defective if decide_verdict(b.detections, conf) == "PASS"]
    rejects = [b.name for b in good if decide_verdict(b.detections, conf) == "FAIL"]

    counts: dict[str, dict[str, int]] = {}
    for board in boards:
        for name, _ in board.truth:
            counts.setdefault(name, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1
        unmatched = list(board.truth)
        kept = [d for d in board.detections if d.confidence >= conf]
        for det in sorted(kept, key=lambda d: -d.confidence):
            tally = counts.setdefault(det.name, {"tp": 0, "fp": 0, "fn": 0})
            match = max((t for t in unmatched if t[0] == det.name),
                        key=lambda t: iou(t[1], det.box), default=None)
            if match and iou(match[1], det.box) >= min_iou:
                unmatched.remove(match)
                tally["tp"] += 1
                tally["fn"] -= 1
            else:
                tally["fp"] += 1

    return {
        "conf": conf,
        "boards": len(boards),
        "defective": len(defective),
        "escapes": len(escapes),
        "escape_rate": _rate(len(escapes), len(defective)),
        "escape_rate_95ci": wilson(len(escapes), len(defective)),
        "false_rejects": len(rejects),
        "false_reject_rate": _rate(len(rejects), len(good)),
        "false_reject_rate_95ci": wilson(len(rejects), len(good)),
        "escaped_boards": escapes,
        "falsely_rejected_boards": rejects,
        "defects": {
            name: {"precision": _rate(c["tp"], c["tp"] + c["fp"]),
                   "recall": _rate(c["tp"], c["tp"] + c["fn"]), **c}
            for name, c in sorted(counts.items())
        },
    }


def pick_threshold(boards: list[Board], escape_cost: float = 10, thresholds=THRESHOLDS) -> float:
    """Threshold with the lowest total cost of mistakes.

    An escape reaches the customer and a false reject costs a second look, so one
    escape counts as ``escape_cost`` false rejects. Putting escapes first at any price
    would favour a threshold that rejects every board. Among equally good thresholds
    the middle one is taken, as it has the most room before either mistake appears.
    """
    def mistakes(conf):
        s = score(boards, conf)
        return s["escapes"] * escape_cost + s["false_rejects"]

    results = {conf: mistakes(conf) for conf in thresholds}
    best = min(results.values())
    tied = [conf for conf in sorted(results) if results[conf] == best]
    return tied[len(tied) // 2]


def main(argv=None, model=None):
    p = argparse.ArgumentParser(description="Escape and false-reject rates of a trained detector")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="path to data.yaml")
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--tune", action="store_true",
                   help="pick the threshold on the val split instead of using --conf")
    p.add_argument("--escape-cost", type=float, default=10,
                   help="with --tune: how many false rejects one escape is worth")
    p.add_argument("--robustness", action="store_true",
                   help="also score the split under changed light, focus, noise and orientation")
    p.add_argument("--out", help="also write the report to this JSON file")
    p.add_argument("--max-escape-rate", type=float,
                   help="exit with 1 if more defective boards than this share get through")
    args = parse_with_config(p, "evaluation", argv)
    if args.tune and args.split == "val":
        p.error("--tune picks the threshold on val, so report on another split")
    if model is None and not Path(args.model).is_file():
        p.error(f"model not found: {args.model}")
    if not Path(args.data).is_file():
        p.error(f"dataset not found: {args.data}")

    # Keep weak detections too: scoring applies the threshold afterwards.
    inspector = Inspector(args.model, conf=min(THRESHOLDS[0], args.conf), model=model)
    try:
        conf = args.conf
        if args.tune:
            conf = pick_threshold(run_split(inspector, args.data, "val"), args.escape_cost)
        report = {"split": args.split, "tuned_on": "val" if args.tune else None,
                  **score(run_split(inspector, args.data, args.split), conf)}
        if args.robustness:
            keys = ("escape_rate", "false_reject_rate")
            report["robustness"] = {}
            for name, change in CONDITIONS.items():
                result = score(run_split(inspector, args.data, args.split, change), conf)
                report["robustness"][name] = {k: result[k] for k in keys}
    except ValueError as exc:
        p.error(str(exc))

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if args.max_escape_rate is not None and (report["escape_rate"] or 0) > args.max_escape_rate:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
