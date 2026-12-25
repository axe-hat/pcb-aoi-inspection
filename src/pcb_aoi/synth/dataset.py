"""Write a YOLO-format detection dataset from the procedural generator."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ..settings import parse_with_config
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


def split_bounds(count: int, split) -> dict[str, tuple[int, int]]:
    """Index range of each split. Every split with a share gets at least one board."""
    if len(split) != len(SPLITS) or any(s < 0 for s in split) or abs(sum(split) - 1) > 1e-6:
        raise ValueError(f"split must be three shares that add up to 1, got {tuple(split)}")
    if split[0] == 0 or split[1] == 0:
        raise ValueError("train and val need a share: YOLO can't train without them")
    n_val = max(1, round(count * split[1]))
    n_test = max(1, round(count * split[2])) if split[2] else 0
    n_train = count - n_val - n_test
    if n_train < 1:
        raise ValueError(f"count={count} is too small for the split {tuple(split)}")
    return {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, count)}


def _remove_old_boards(folder: Path) -> None:
    """Drop boards from an earlier run. Left in place, a smaller or re-seeded dataset
    would silently train on them too. Only files this writer creates are touched."""
    for pattern in ("board_*.png", "board_*.txt"):
        for path in folder.glob(pattern):
            path.unlink()


def build_dataset(out_dir: str | Path, count: int = 500,
                  split=(0.8, 0.1, 0.1), seed: int = 0,
                  cfg: GenConfig | None = None) -> Path:
    cfg = cfg or GenConfig()
    bounds = split_bounds(count, split)
    out = Path(out_dir)
    gen = BoardGenerator(cfg)

    for split_name in SPLITS:
        for kind in ("images", "labels"):
            folder = out / kind / split_name
            folder.mkdir(parents=True, exist_ok=True)
            _remove_old_boards(folder)
        # Ultralytics caches labels next to the folder; a stale cache hides new boards.
        (out / "labels" / f"{split_name}.cache").unlink(missing_ok=True)

    for split_name, (lo, hi) in bounds.items():
        for i in range(lo, hi):
            # (seed, i), not seed + i: with the sum, datasets 0 and 1 would share
            # all but one board, so one couldn't be used to test a model from the other.
            img, labels = gen.sample((seed, i))
            stem = f"board_{i:05d}"
            img.save(out / "images" / split_name / f"{stem}.png")
            lines = []
            for lab in labels:
                y = _to_yolo(lab, cfg.width, cfg.height)
                if y is not None:
                    lines.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(*y))
            (out / "labels" / split_name / f"{stem}.txt").write_text(
                "\n".join(lines), encoding="utf-8")

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate a synthetic PCB dataset in YOLO format")
    p.add_argument("--out", default="dataset")
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--defect-free-ratio", type=float, default=0.4)
    p.add_argument("--split", type=float, nargs=3, default=(0.8, 0.1, 0.1),
                   metavar=("TRAIN", "VAL", "TEST"), help="shares that add up to 1")
    args = parse_with_config(p, "dataset", argv)

    try:
        cfg = GenConfig(defect_free_ratio=args.defect_free_ratio)
        yaml_path = build_dataset(args.out, count=args.count, split=args.split,
                                  seed=args.seed, cfg=cfg)
    except ValueError as exc:
        p.error(str(exc))
    print(f"dataset ready: {yaml_path}")


if __name__ == "__main__":
    main()
