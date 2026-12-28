"""A stand-in detector shared by the tests."""
from pathlib import Path


class _T:
    def __init__(self, v):
        self._v = v

    def item(self):
        return self._v

    def tolist(self):
        return list(self._v)


class _Box:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = [_T(cls)], [_T(conf)], [_T(xyxy)]


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class GroundTruthModel:
    """Returns the generator's own labels for an image, as YOLO would."""

    def __init__(self, labels_dir: Path, width: int, height: int, score: float = 0.9):
        self.labels_dir, self.w, self.h, self.score = labels_dir, width, height, score
        self.calls = 0

    def __call__(self, image, conf=0.25, verbose=False):
        self.calls += 1
        boxes = []
        txt = self.labels_dir / (Path(image).stem + ".txt")
        for line in txt.read_text().splitlines():
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * self.w, float(cy) * self.h, float(bw) * self.w, float(bh) * self.h
            if self.score >= conf:
                boxes.append(_Box(int(c), self.score, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
        return [_Result(boxes)]
