import numpy as np
import pytest

from pcb_aoi.synth import BoardGenerator, GenConfig, CLASS_NAMES
from pcb_aoi.synth import CLASS_IDS
from pcb_aoi.synth.dataset import _to_yolo, build_dataset, split_bounds
from pcb_aoi.synth.generator import Component, _moved_box


def test_same_seed_is_reproducible():
    gen = BoardGenerator(GenConfig())
    img_a, labels_a = gen.sample(seed=123)
    img_b, labels_b = gen.sample(seed=123)
    assert np.array_equal(np.array(img_a), np.array(img_b))
    assert [(l.cls, l.box) for l in labels_a] == [(l.cls, l.box) for l in labels_b]


def test_different_seed_differs():
    gen = BoardGenerator(GenConfig())
    a = np.array(gen.sample(seed=1)[0])
    b = np.array(gen.sample(seed=2)[0])
    assert not np.array_equal(a, b)


def test_labels_are_valid_classes_and_boxes():
    gen = BoardGenerator(GenConfig(defect_free_ratio=0.0))
    for seed in range(30):
        _, labels = gen.sample(seed=seed)
        for lab in labels:
            assert 0 <= lab.cls < len(CLASS_NAMES)
            x1, y1, x2, y2 = lab.box
            assert x2 > x1 and y2 > y1
            assert 0 <= x1 and 0 <= y1 and x2 <= 512 and y2 <= 512


def test_clean_boards_have_no_labels():
    gen = BoardGenerator(GenConfig(defect_free_ratio=1.0))
    for seed in range(10):
        _, labels = gen.sample(seed=seed)
        assert labels == []


def test_yolo_normalisation_in_unit_range():
    from pcb_aoi.synth.generator import Label
    y = _to_yolo(Label(0, (100, 100, 200, 260)), 512, 512)
    cls, cx, cy, w, h = y
    assert cls == 0
    for v in (cx, cy, w, h):
        assert 0.0 <= v <= 1.0


def test_build_dataset_writes_yolo_layout(tmp_path):
    yaml_path = build_dataset(tmp_path, count=12, split=(0.5, 0.25, 0.25), seed=0)
    assert yaml_path.exists()
    for split in ("train", "val", "test"):
        imgs = list((tmp_path / "images" / split).glob("*.png"))
        lbls = list((tmp_path / "labels" / split).glob("*.txt"))
        assert imgs and len(imgs) == len(lbls)


def test_misaligned_parts_are_always_visibly_off():
    cfg = GenConfig()
    gen = BoardGenerator(cfg)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        angle, (dx, dy) = gen._misalignment(rng)
        assert abs(angle) <= cfg.max_tilt and max(abs(dx), abs(dy)) <= cfg.max_shift
        assert abs(angle) >= cfg.min_tilt or max(abs(dx), abs(dy)) >= cfg.min_shift


def test_misaligned_label_follows_the_part():
    comp = Component("qfp", 100, 100, 80, 40)
    assert _moved_box(comp, 0, (5, -3)) == (105, 97, 185, 137)
    # A quarter turn swaps width and height around the same centre (140, 120).
    x1, y1, x2, y2 = _moved_box(comp, 90, (0, 0))
    assert (abs(x1 - 120) <= 1 and abs(x2 - 160) <= 1 and abs(y1 - 80) <= 1 and abs(y2 - 160) <= 1)


def test_misaligned_label_encloses_the_drawn_chip_body():
    gen = BoardGenerator(GenConfig(defect_free_ratio=0.0, max_defects=1))
    checked = 0
    for seed in range(120):
        img, labels = gen.sample(seed)
        for lab in (l for l in labels if l.cls == CLASS_IDS["misaligned_component"]):
            x1, y1, x2, y2 = lab.box
            # The chip body is the only large near-black area; it must sit inside
            # the box and reach close to all four of its sides.
            pad = 12
            crop = np.array(img)[y1 - pad:y2 + pad, x1 - pad:x2 + pad].astype(int)
            ys, xs = np.nonzero(crop.max(axis=2) < 45)
            assert xs.min() >= pad - 1 and xs.max() <= pad + (x2 - x1) + 1
            assert ys.min() >= pad - 1 and ys.max() <= pad + (y2 - y1) + 1
            assert xs.min() <= pad + 4 and xs.max() >= pad + (x2 - x1) - 4
            checked += 1
    assert checked > 10


def test_datasets_with_neighbouring_seeds_share_no_boards(tmp_path):
    for seed in (0, 1):
        build_dataset(tmp_path / str(seed), count=10, seed=seed)
    boards = [{p.read_bytes() for p in (tmp_path / s / "images").rglob("*.png")} for s in "01"]
    assert len(boards[0]) == len(boards[1]) == 10
    assert not boards[0] & boards[1]


def test_rebuilding_smaller_leaves_no_old_boards(tmp_path):
    build_dataset(tmp_path, count=20)
    (tmp_path / "images" / "train" / "mine.png").write_bytes(b"not ours")
    (tmp_path / "labels" / "train.cache").write_bytes(b"stale")
    build_dataset(tmp_path, count=10)
    assert len(list((tmp_path / "images").rglob("board_*.png"))) == 10
    assert len(list((tmp_path / "labels").rglob("board_*.txt"))) == 10
    assert (tmp_path / "images" / "train" / "mine.png").exists()
    assert not (tmp_path / "labels" / "train.cache").exists()


def test_every_split_gets_a_board():
    assert split_bounds(5, (0.8, 0.1, 0.1)) == {"train": (0, 3), "val": (3, 4), "test": (4, 5)}
    assert split_bounds(500, (0.8, 0.1, 0.1)) == {
        "train": (0, 400), "val": (400, 450), "test": (450, 500)}
    assert split_bounds(10, (0.8, 0.2, 0))["test"] == (10, 10)


@pytest.mark.parametrize("count,split", [
    (2, (0.8, 0.1, 0.1)), (0, (0.8, 0.1, 0.1)), (10, (0.8, 0.1, 0.2)),
    (10, (1.2, -0.1, -0.1)), (10, (0.9, 0.1)), (10, (1.0, 0.0, 0.0)),
])
def test_bad_splits_are_refused_before_writing(tmp_path, count, split):
    with pytest.raises(ValueError):
        build_dataset(tmp_path / "out", count=count, split=split)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad", [
    {"defect_free_ratio": 1.5}, {"max_defects": 0}, {"min_tilt": 0}, {"min_shift": 9},
])
def test_bad_generator_settings_are_refused(bad):
    with pytest.raises(ValueError):
        GenConfig(**bad)
