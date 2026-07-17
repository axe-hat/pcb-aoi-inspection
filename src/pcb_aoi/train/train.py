"""Train a YOLOv8 detector on the synthetic PCB dataset.

Thin wrapper around Ultralytics that also drops a metrics.json next to the run
so downstream tooling (and the README) can read real numbers instead of
hand-copied ones.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def train(data: str, model: str = "yolov8n.pt", epochs: int = 50,
          imgsz: int = 512, batch: int = 16, project: str = "runs",
          name: str = "aoi", device=None) -> dict:
    from ultralytics import YOLO

    net = YOLO(model)
    result = net.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch,
                       project=project, name=name, device=device, verbose=False)

    save_dir = Path(getattr(result, "save_dir", Path(project) / name))
    val = net.val(data=data, imgsz=imgsz, device=device, verbose=False)
    metrics = {
        "model": model,
        "epochs": epochs,
        "imgsz": imgsz,
        "map50": round(float(val.box.map50), 4),
        "map50_95": round(float(val.box.map), 4),
        "speed_ms": {k: round(float(v), 3) for k, v in val.speed.items()},
        "weights": str(save_dir / "weights" / "best.pt"),
    }
    (save_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description="Train the PCB AOI detector")
    p.add_argument("--data", required=True, help="path to data.yaml")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="aoi")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    metrics = train(args.data, model=args.model, epochs=args.epochs,
                    imgsz=args.imgsz, batch=args.batch, project=args.project,
                    name=args.name, device=args.device)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
