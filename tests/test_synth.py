import numpy as np

from pcb_aoi.synth import BoardGenerator, GenConfig, CLASS_NAMES
from pcb_aoi.synth.dataset import _to_yolo, build_dataset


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
