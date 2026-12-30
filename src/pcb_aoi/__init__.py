"""Automated optical inspection for PCBs: synthetic data, detection, verdict logic."""

__version__ = "0.2.0"

DEFECT_CLASSES = [
    "missing_component",
    "misaligned_component",
    "solder_bridge",
    "wrong_polarity",
]
