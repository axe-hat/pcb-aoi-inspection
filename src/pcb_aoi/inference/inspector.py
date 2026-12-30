"""Run the trained detector over a board and turn detections into a verdict."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from .. import DEFECT_CLASSES
from ..settings import parse_with_config


@dataclass
class Detection:
    name: str
    confidence: float
    box: tuple[int, int, int, int]


@dataclass
class InspectionResult:
    verdict: str
    detections: list[Detection] = field(default_factory=list)
    latency_ms: float = 0.0
    timestamp: str = ""
    error: str = ""  # set when the verdict is ERROR


def decide_verdict(detections: list[Detection], conf_threshold: float = 0.35) -> str:
    """A board fails if any defect clears the confidence threshold."""
    return "FAIL" if any(d.confidence >= conf_threshold for d in detections) else "PASS"


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")


def collect_images(folder: str | Path) -> list[Path]:
    """Board images in a folder, any case of extension, in a stable order."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def load_model(path: str | Path):
    """Load YOLO weights. Imported here, as Ultralytics pulls in torch."""
    from ultralytics import YOLO
    return YOLO(str(path))


class Inspector:
    def __init__(self, model_path: str | None = None, conf: float = 0.35, model=None):
        """Load a YOLO weights file, or take an already-built model object."""
        if model is None:
            if not model_path:
                raise ValueError("pass model_path or model")
            model = load_model(model_path)
        self.model = model
        self.conf = conf
        # A model trained with its own class list knows its names better than we do.
        names = getattr(model, "names", None) or DEFECT_CLASSES
        self.names = dict(names) if isinstance(names, dict) else dict(enumerate(names))

    def inspect(self, image) -> InspectionResult:
        t0 = time.perf_counter()
        results = self.model(image, conf=self.conf, verbose=False)
        latency = (time.perf_counter() - t0) * 1000

        detections: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                cid = int(b.cls[0].item())
                name = self.names.get(cid, str(cid))
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                detections.append(Detection(name, float(b.conf[0].item()), (x1, y1, x2, y2)))

        return InspectionResult(
            verdict=decide_verdict(detections, self.conf),
            detections=detections,
            latency_ms=round(latency, 2),
            timestamp=datetime.now(UTC).isoformat(),
        )

    def inspect_file(self, path: str | Path) -> InspectionResult:
        """Inspect an image file. One that can't be read or inspected gets the
        verdict ERROR instead of raising, so a bad frame doesn't stop the line."""
        try:
            with Image.open(path) as img:
                img.load()
            return self.inspect(str(path))
        except Exception as exc:
            return InspectionResult(
                verdict="ERROR", error=f"{type(exc).__name__}: {exc}",
                timestamp=datetime.now(UTC).isoformat())


def inspect_batch(inspector: Inspector, paths, gpio, log):
    """Inspect boards in order, signal each verdict and log it. Yields (path, result).

    Only a clean PASS releases a board: FAIL and ERROR both fire the reject line,
    because a board nobody could inspect must not ship.
    """
    for path in paths:
        res = inspector.inspect_file(path)
        (gpio.pass_board if res.verdict == "PASS" else gpio.fail_board)()
        log.record(res, board_id=Path(path).stem)
        yield path, res


def main(argv=None, model=None):
    from .audit import AuditLog, summarize
    from .gpio import GPIO_BACKENDS

    p = argparse.ArgumentParser(description="Inspect one board or a folder of boards")
    p.add_argument("--model", required=True)
    p.add_argument("--image", help="single image path")
    p.add_argument("--batch", help="directory of images")
    p.add_argument("--audit", default="audit.jsonl")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--gpio", choices=sorted(GPIO_BACKENDS), default="simulated")
    p.add_argument("--gpio-pin", type=int, default=7, help="BCM pin of the reject line")
    p.add_argument("--strict", action="store_true",
                   help="exit with 1 if any board failed or couldn't be inspected")
    args = parse_with_config(p, "inference", argv)
    if not 0 < args.conf < 1:
        p.error("--conf must be between 0 and 1")

    if args.image and args.batch:
        p.error("pass --image or --batch, not both")
    if args.image:
        paths = [Path(args.image)]
        if not paths[0].is_file():
            p.error(f"image not found: {args.image}")
    elif args.batch:
        if not Path(args.batch).is_dir():
            p.error(f"not a directory: {args.batch}")
        paths = collect_images(args.batch)
        if not paths:
            p.error(f"no images ({', '.join(IMAGE_SUFFIXES)}) in {args.batch}")
    else:
        p.error("pass --image or --batch")

    if model is None and not Path(args.model).is_file():
        p.error(f"model not found: {args.model}")

    inspector = Inspector(args.model, conf=args.conf, model=model)
    log = AuditLog(args.audit)
    try:
        gpio = GPIO_BACKENDS[args.gpio](pin=args.gpio_pin)
    except RuntimeError as exc:
        p.error(str(exc))
    try:
        for path, res in inspect_batch(inspector, paths, gpio, log):
            if res.error:
                print(f"could not inspect {path}: {res.error}", file=sys.stderr)
    finally:
        gpio.close()

    # This run only: the log keeps every earlier run as well.
    summary = summarize(args.audit, run_id=log.run_id)
    print(json.dumps(summary, indent=2))
    if args.strict and summary["pass"] != summary["total"]:
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    main()
