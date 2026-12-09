"""Run the trained detector over a board and turn detections into a verdict."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .. import DEFECT_CLASSES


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


def decide_verdict(detections: list[Detection], conf_threshold: float = 0.35) -> str:
    """A board fails if any defect clears the confidence threshold."""
    return "FAIL" if any(d.confidence >= conf_threshold for d in detections) else "PASS"


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")


def collect_images(folder: str | Path) -> list[Path]:
    """Board images in a folder, any case of extension, in a stable order."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


class Inspector:
    def __init__(self, model_path: str | None = None, conf: float = 0.35, model=None):
        """Load a YOLO weights file, or take an already-built model object."""
        if model is None:
            if not model_path:
                raise ValueError("pass model_path or model")
            from ultralytics import YOLO
            model = YOLO(model_path)
        self.model = model
        self.conf = conf

    def inspect(self, image) -> InspectionResult:
        import time
        t0 = time.perf_counter()
        results = self.model(image, conf=self.conf, verbose=False)
        latency = (time.perf_counter() - t0) * 1000

        detections: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                cid = int(b.cls[0].item())
                name = DEFECT_CLASSES[cid] if cid < len(DEFECT_CLASSES) else str(cid)
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                detections.append(Detection(name, float(b.conf[0].item()), (x1, y1, x2, y2)))

        return InspectionResult(
            verdict=decide_verdict(detections, self.conf),
            detections=detections,
            latency_ms=round(latency, 2),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


def main(argv=None, model=None):
    from .audit import AuditLog, summarize
    from .gpio import SimulatedGpio

    p = argparse.ArgumentParser(description="Inspect one board or a folder of boards")
    p.add_argument("--model", required=True)
    p.add_argument("--image", help="single image path")
    p.add_argument("--batch", help="directory of images")
    p.add_argument("--audit", default="audit.jsonl")
    p.add_argument("--conf", type=float, default=0.35)
    args = p.parse_args(argv)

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

    inspector = Inspector(args.model, conf=args.conf, model=model)
    log = AuditLog(args.audit)
    gpio = SimulatedGpio(logger=lambda m: None)

    for path in paths:
        res = inspector.inspect(str(path))
        (gpio.fail_board if res.verdict == "FAIL" else gpio.pass_board)()
        log.record(res, board_id=path.stem)

    summary = summarize(args.audit)
    print(summary)
    return summary


if __name__ == "__main__":
    main()
