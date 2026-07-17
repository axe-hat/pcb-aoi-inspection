"""Write a YOLO-format detection dataset from the procedural generator."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from .config import GenConfig, CLASS_NAMES
from .generator import BoardGenerator, Label

SPLITS = ("train", "val", "test")


def _to_yolo(label: Label, w: int, h: int):
    x1, y1, x2, y2 = label.box
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    return label.cls, cx, cy, bw / w, bh / h


def build_dataset(out_dir: str | Path, count: int = 500,
                  split=(0.8, 0.1, 0.1), seed: int = 0,
                  cfg: GenConfig | None = None) -> Path:
    cfg = cfg or GenConfig()
    out = Path(out_dir)
    gen = BoardGenerator(cfg)

    for split_name in SPLITS:
        (out / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    n_train = int(count * split[0])
    n_val = int(count * split[1])
    bounds = {"train": (0, n_train),
              "val": (n_train, n_train + n_val),
              "test": (n_train + n_val, count)}

    for split_name, (lo, hi) in bounds.items():
        for i in range(lo, hi):
            img, labels = gen.sample(seed=seed + i)
            stem = f"board_{i:05d}"
            img.save(out / "images" / split_name / f"{stem}.png")
            lines = []
            for lab in labels:
                y = _to_yolo(lab, cfg.width, cfg.height)
                if y is not None:
                    lines.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(*y))
            (out / "labels" / split_name / f"{stem}.txt").write_text("\n".join(lines))

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    return yaml_path


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate a synthetic PCB dataset in YOLO format")
    p.add_argument("--out", default="dataset")
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--defect-free-ratio", type=float, default=0.4)
    args = p.parse_args(argv)

    cfg = GenConfig(defect_free_ratio=args.defect_free_ratio)
    yaml_path = build_dataset(args.out, count=args.count, seed=args.seed, cfg=cfg)
    print(f"dataset ready: {yaml_path}")


if __name__ == "__main__":
    main()
