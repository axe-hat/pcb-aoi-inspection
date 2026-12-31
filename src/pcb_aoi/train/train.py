"""Train a YOLOv8 detector on the synthetic PCB dataset.

Thin wrapper around Ultralytics that also drops a metrics.json next to the run
so downstream tooling (and the README) can read real numbers instead of
hand-copied ones. The numbers come from the test split: best.pt is picked by its
score on val, so quoting val again would flatter the model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..settings import parse_with_config

# Mirroring is safe: a chip's pin-1 dot is judged against the dot printed on the board,
# and both move together. (It wouldn't be if "good" meant one fixed corner.)
AUGMENTATION = {"fliplr": 0.5, "flipud": 0.5}


def train(data: str, model: str = "yolov8n.pt", epochs: int = 50,
          imgsz: int = 512, batch: int = 16, project: str = "runs",
          name: str = "aoi", device=None, seed: int = 0,
          cache: bool = False) -> dict:
    from ultralytics import YOLO

    net = YOLO(model)
    # Absolute: Ultralytics puts a relative project under its own runs/detect folder.
    result = net.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch,
                       project=str(Path(project).resolve()), name=name, device=device,
                       seed=seed, cache="ram" if cache else False, verbose=False, **AUGMENTATION)

    save_dir = Path(result.save_dir)
    test = net.val(data=data, split="test", imgsz=imgsz, device=device,
                   project=str(save_dir), name="test", verbose=False)
    metrics = {
        "model": model,
        "epochs": epochs,
        "imgsz": imgsz,
        "seed": seed,
        "split": "test",
        "map50": round(float(test.box.map50), 4),
        "map50_95": round(float(test.box.map), 4),
        "speed_ms": {k: round(float(v), 3) for k, v in test.speed.items()},
        "weights": str(save_dir / "weights" / "best.pt"),
    }
    (save_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", action="store_true",
                   help="keep the images in memory: faster, about 1.2 GB per 1000 boards")
    args = parse_with_config(p, "train", argv)

    metrics = train(args.data, model=args.model, epochs=args.epochs,
                    imgsz=args.imgsz, batch=args.batch, project=args.project,
                    name=args.name, device=args.device, seed=args.seed, cache=args.cache)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
