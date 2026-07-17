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

    # Colour palette (RGB). Values picked to look like a green solder-mask FR4
    # board with tinned copper and black IC bodies.
    fr4: tuple = (35, 120, 35)
    copper: tuple = (184, 115, 51)
    silver: tuple = (192, 192, 192)
    ic_body: tuple = (25, 25, 25)
    trace_dark: tuple = (20, 80, 20)
