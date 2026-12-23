from dataclasses import dataclass

# Single source of truth for the label taxonomy. Order defines the class id.
CLASS_NAMES = [
    "missing_component",
    "misaligned_component",
    "solder_bridge",
    "wrong_polarity",
]
CLASS_IDS = {name: i for i, name in enumerate(CLASS_NAMES)}


@dataclass
class GenConfig:
    width: int = 512
    height: int = 512

    # Board layout is randomised, but a defect is only injected on some boards.
    # Roughly this fraction come off the line clean.
    defect_free_ratio: float = 0.4
    max_defects: int = 2

    # A misaligned part is tilted by at least min_tilt degrees or shifted by at
    # least min_shift pixels. Less than that is within placement tolerance, and
    # labelling it a defect would only teach the detector noise.
    min_tilt: int = 4
    max_tilt: int = 15
    min_shift: int = 4
    max_shift: int = 6

    # Colour palette (RGB). Values picked to look like a green solder-mask FR4
    # board with tinned copper and black IC bodies.
    fr4: tuple = (35, 120, 35)
    copper: tuple = (184, 115, 51)
    silver: tuple = (192, 192, 192)
    ic_body: tuple = (25, 25, 25)
    trace_dark: tuple = (20, 80, 20)

    def __post_init__(self):
        if not 0.0 <= self.defect_free_ratio <= 1.0:
            raise ValueError("defect_free_ratio must be between 0 and 1")
        if self.max_defects < 1:
            raise ValueError("max_defects must be at least 1")
        if not (0 < self.min_tilt <= self.max_tilt and 0 < self.min_shift <= self.max_shift):
            raise ValueError("misalignment limits must satisfy 0 < min <= max")
