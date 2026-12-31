from dataclasses import dataclass

# Single source of truth for the label taxonomy. Order defines the class id.
CLASS_NAMES = [
    "missing_component",
    "misaligned_component",
    "solder_bridge",
    "wrong_polarity",
]
CLASS_IDS = {name: i for i, name in enumerate(CLASS_NAMES)}

# Solder-mask colours (RGB) boards are made in. Purple is kept out of training so
# the robustness check has a colour the detector has never seen.
MASKS = {
    "green": (35, 120, 35),
    "dark_green": (18, 72, 40),
    "blue": (28, 58, 140),
    "red": (150, 30, 34),
    "black": (38, 38, 42),
    "white": (214, 214, 206),
}
UNSEEN_MASKS = {"purple": (88, 34, 120)}


@dataclass
class GenConfig:
    width: int = 512
    height: int = 512

    # Roughly this fraction of boards comes off the line clean.
    defect_free_ratio: float = 0.4
    max_defects: int = 2

    # Real placement is never perfect. Every good part is off by up to this much,
    # so the detector learns that a small offset is not a defect.
    tolerance_tilt: float = 1.5
    tolerance_shift: float = 1.5

    # A misaligned part is tilted by at least min_tilt degrees or shifted by at
    # least min_shift pixels: clearly outside the tolerance above.
    min_tilt: float = 5
    max_tilt: float = 15
    min_shift: float = 5
    max_shift: float = 8

    # Camera and light. 0 gives a flat scan, 1 the full range (see camera.py).
    camera: float = 1.0
    masks: tuple[str, ...] = tuple(MASKS)

    def __post_init__(self):
        if not 0.0 <= self.defect_free_ratio <= 1.0:
            raise ValueError("defect_free_ratio must be between 0 and 1")
        if self.max_defects < 1:
            raise ValueError("max_defects must be at least 1")
        if not (0 <= self.tolerance_tilt < self.min_tilt <= self.max_tilt
                and 0 <= self.tolerance_shift < self.min_shift <= self.max_shift):
            raise ValueError("misalignment limits must satisfy tolerance < min <= max")
        if self.camera < 0:
            raise ValueError("camera must be 0 or more")
        unknown = set(self.masks) - set(MASKS) - set(UNSEEN_MASKS)
        if unknown or not self.masks:
            raise ValueError(f"unknown solder mask: {', '.join(sorted(unknown)) or '(none given)'}")
