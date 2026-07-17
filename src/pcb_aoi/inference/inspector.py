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


class Inspector:
    def __init__(self, model_path: str, conf: float = 0.35):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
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


def main(argv=None):
    from .audit import AuditLog, summarize
    from .gpio import SimulatedGpio

    p = argparse.ArgumentParser(description="Inspect one board or a folder of boards")
    p.add_argument("--model", required=True)
    p.add_argument("--image", help="single image path")
    p.add_argument("--batch", help="directory of images")
    p.add_argument("--audit", default="audit.jsonl")
    p.add_argument("--conf", type=float, default=0.35)
    args = p.parse_args(argv)

    inspector = Inspector(args.model, conf=args.conf)
    log = AuditLog(args.audit)
    gpio = SimulatedGpio(logger=lambda m: None)

    if args.image:
        paths = [Path(args.image)]
    elif args.batch:
        paths = sorted(Path(args.batch).glob("*.png")) + sorted(Path(args.batch).glob("*.jpg"))
    else:
        p.error("pass --image or --batch")

    for path in paths:
        res = inspector.inspect(str(path))
        (gpio.fail_board if res.verdict == "FAIL" else gpio.pass_board)()
        log.record(res, board_id=path.stem)

    print(summarize(args.audit))


if __name__ == "__main__":
    main()
