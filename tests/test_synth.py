import numpy as np
import pytest
from PIL import Image, ImageDraw

from pcb_aoi.synth import CLASS_IDS, CLASS_NAMES, BoardGenerator, GenConfig
from pcb_aoi.synth.camera import project, sample_view, warp
from pcb_aoi.synth.config import MASKS, UNSEEN_MASKS
from pcb_aoi.synth.dataset import _to_yolo, build_dataset, split_bounds
from pcb_aoi.synth.generator import Component, _bounds, _corner, _moved, _pin_boxes


def test_same_seed_is_reproducible():
    gen = BoardGenerator(GenConfig())
    img_a, labels_a = gen.sample(seed=123)
    img_b, labels_b = gen.sample(seed=123)
    assert np.array_equal(np.array(img_a), np.array(img_b))
    assert [(lab.cls, lab.box) for lab in labels_a] == [(lab.cls, lab.box) for lab in labels_b]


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


def _boards(n, **cfg):
    gen = BoardGenerator(GenConfig(**cfg))
    return [gen.sample((9, i)) for i in range(n)]


def test_good_and_misaligned_parts_never_overlap():
    cfg = GenConfig()
    gen = BoardGenerator(cfg)
    rng = np.random.default_rng(0)
    for kind in ("chip", "passive"):
        for _ in range(1000):
            angle, shift = gen._placement(rng, False, kind)
            assert abs(angle) <= cfg.tolerance_tilt and max(map(abs, shift)) <= cfg.tolerance_shift
            angle, shift = gen._placement(rng, True, kind)
            assert abs(angle) <= cfg.max_tilt and max(map(abs, shift)) <= cfg.max_shift
            assert abs(angle) >= cfg.min_tilt or max(map(abs, shift)) >= cfg.min_shift


def test_misaligned_label_follows_the_part():
    comp = Component("chip", 100, 100, 80, 40)
    assert _bounds(_moved(comp, 0, (5, -3)), 512, 512) == (105, 97, 185, 137)
    # A quarter turn swaps width and height around the same centre (140, 120).
    x1, y1, x2, y2 = _bounds(_moved(comp, 90, (0, 0)), 512, 512)
    assert abs(x1 - 120) <= 1 and abs(x2 - 160) <= 1 and abs(y1 - 80) <= 1 and abs(y2 - 160) <= 1


def test_label_encloses_the_drawn_chip_body_seen_through_the_camera():
    """Drawing and label take different routes (image warp, point projection): compare them."""
    cfg = GenConfig(masks=("white",), camera=1.0)
    gen = BoardGenerator(cfg)
    comp = Component("chip", 180, 200, 110, 70, body=(0, 0, 0))
    for seed in range(40):
        rng = np.random.default_rng(seed)
        style = gen._style(rng)
        style.solder = (230, 230, 230)  # so that the body is the only dark thing in the picture
        img = Image.new("RGB", (512, 512), (255, 255, 255))
        points = gen._render(img, ImageDraw.Draw(img), comp, CLASS_IDS["misaligned_component"], style, rng)
        view = sample_view(rng, 512, 512, 1.0)
        x1, y1, x2, y2 = _bounds(project(view, points), 512, 512)
        ys, xs = np.nonzero(np.array(warp(img, view, (255, 255, 255))).max(axis=2) < 60)
        assert abs(xs.min() - x1) <= 3 and abs(xs.max() - x2) <= 3
        assert abs(ys.min() - y1) <= 3 and abs(ys.max() - y2) <= 3


def test_wrong_polarity_means_the_dot_disagrees_with_the_printed_one():
    gen = BoardGenerator(GenConfig())
    for seed in range(60):
        rng = np.random.default_rng(seed)
        style = gen._style(rng)
        w, h = ((80, 80), (100, 60))[seed % 2]
        comp = Component("chip", 200, 200, w, h, pin1=seed % 4)
        for defect in (None, CLASS_IDS["wrong_polarity"]):
            img = Image.new("RGB", (512, 512), style.mask)
            box = gen._render(img, ImageDraw.Draw(img), comp, defect, style, rng)
            brightness = [np.array(img.crop((int(x) - 2, int(y) - 2, int(x) + 3, int(y) + 3))).mean()
                          for x, y in (_corner(comp, c, 9) for c in range(4))]
            dot = int(np.argmax(brightness))
            assert (dot == comp.pin1) == (defect is None)
            if defect is not None:  # the box holds the chip's dot, and no printed one
                x1, y1, x2, y2 = _bounds(box, 512, 512)
                for corner, inset, inside in ((dot, 9, True), (comp.pin1, -14, False)):
                    x, y = _corner(comp, corner, inset)
                    assert (x1 < x < x2 and y1 < y < y2) == inside


def test_defects_are_not_given_away_by_position_or_layout():
    boards = _boards(300, defect_free_ratio=0.0, max_defects=1, camera=0)
    for cls in range(len(CLASS_NAMES)):
        boxes = np.array([lab.box for _, labels in boards for lab in labels if lab.cls == cls])
        assert len(boxes) > 40, CLASS_NAMES[cls]
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        assert centres.std(axis=0).min() > 70  # spread over the board, not a few fixed spots


def test_nothing_on_a_good_board_looks_like_a_bridge():
    """Vias keep clear of parts: solder between two pins would be an unlabelled bridge."""
    gen = BoardGenerator(GenConfig(camera=0))
    gaps = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        style = gen._style(rng)
        img = gen._substrate(style, np.random.default_rng(0))
        comps = gen._layout(rng)
        style.solder = (255, 0, 255)
        gen._traces(ImageDraw.Draw(img), comps, style, rng)
        for comp in (c for c in comps if c.kind == "chip"):
            for x1, y1, x2, y2 in _pin_boxes(comp):
                crop = np.array(img)[y1:y2, x1 - 4:x2 + 4].reshape(-1, 3)
                assert not (crop == style.solder).all(axis=1).any()
                gaps += 1
    assert gaps > 500


def test_every_defect_can_be_seen():
    """Draw each defect and the good part with the same random numbers: they must differ."""
    gen = BoardGenerator(GenConfig(camera=0))
    for mask in (*MASKS, *UNSEEN_MASKS):
        gen.cfg.masks = (mask,)
        for seed in range(12):
            for name, cls in CLASS_IDS.items():
                pictures, box = [], None
                for defect in (cls, None):
                    rng = np.random.default_rng(seed)
                    style = gen._style(rng)
                    comp = Component("chip", 200, 200, 90, 60, pin1=1)
                    img = Image.new("RGB", (512, 512), style.mask)
                    gen._silkscreen(ImageDraw.Draw(img), [comp], style, np.random.default_rng(0))
                    box = gen._render(img, ImageDraw.Draw(img), comp, defect, style, rng) or box
                    pictures.append(np.array(img.convert("L")).astype(int))
                x1, y1, x2, y2 = _bounds(box, 512, 512)
                change = np.abs(pictures[0] - pictures[1])[y1:y2, x1:x2]
                assert (change > 40).sum() >= 25, (mask, seed, name)


def test_camera_zero_is_a_flat_scan():
    (img, _), = _boards(1, camera=0)
    # No warp: the board fills the picture, so a corner has the board's own colour.
    assert abs(np.array(img)[:6, :6].mean() - np.array(img)[-6:, -6:].mean()) < 40


def test_unseen_colour_is_not_in_the_training_colours():
    assert not set(UNSEEN_MASKS) & set(GenConfig().masks)
    _boards(3, masks=tuple(UNSEEN_MASKS))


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


def test_worker_processes_write_the_same_boards(tmp_path):
    for workers in (1, 2):
        build_dataset(tmp_path / str(workers), count=10, workers=workers)
    files = [{p.relative_to(tmp_path / w): p.read_bytes() for p in (tmp_path / w).rglob("board_*")}
             for w in "12"]
    assert len(files[0]) == 20 and files[0] == files[1]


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
    {"defect_free_ratio": 1.5}, {"max_defects": 0}, {"min_tilt": 1}, {"min_shift": 9},
    {"camera": -1}, {"masks": ("pink",)}, {"masks": ()},
])
def test_bad_generator_settings_are_refused(bad):
    with pytest.raises(ValueError):
        GenConfig(**bad)
