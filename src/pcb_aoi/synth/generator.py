"""Procedural PCB renderer.

Each board is laid out from a seeded RNG, a handful of components are placed,
and zero or more manufacturing defects are injected. The generator hands back
the rendered image plus the pixel-space boxes of whatever went wrong, which the
dataset writer turns into YOLO labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .config import GenConfig, CLASS_IDS


@dataclass
class Label:
    cls: int
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


@dataclass
class Component:
    kind: str  # "qfp" or "resistor"
    x: int
    y: int
    w: int
    h: int
    tag: str = ""

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


class BoardGenerator:
    def __init__(self, cfg: GenConfig | None = None):
        self.cfg = cfg or GenConfig()

    def sample(self, seed: int) -> tuple[Image.Image, list[Label]]:
        rng = np.random.default_rng(seed)
        img = self._substrate(rng)
        draw = ImageDraw.Draw(img)

        self._background_traces(draw, rng)
        components = self._layout(rng)
        plan = self._plan_defects(components, rng)

        labels: list[Label] = []
        for idx, comp in enumerate(components):
            defect = plan.get(idx)
            label = self._render_component(img, draw, comp, defect, rng)
            if label is not None:
                labels.append(label)

        self._silkscreen(draw, rng)
        return img, labels

    # ---- board substrate & routing -------------------------------------

    def _substrate(self, rng: np.random.Generator) -> Image.Image:
        c = self.cfg
        base = np.empty((c.height, c.width, 3), dtype=np.int16)
        base[:, :] = c.fr4
        noise = rng.integers(-18, 18, size=(c.height, c.width, 3))
        arr = np.clip(base + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    def _background_traces(self, draw: ImageDraw.ImageDraw, rng: np.random.Generator) -> None:
        c = self.cfg
        for _ in range(rng.integers(35, 60)):
            x1, y1 = int(rng.integers(0, c.width)), int(rng.integers(0, c.height))
            x2 = x1 + int(rng.integers(-90, 90))
            y2 = y1 + int(rng.integers(-90, 90))
            # Manhattan routing with a single elbow.
            elbow = (x2, y1) if rng.random() < 0.5 else (x1, y2)
            width = int(rng.integers(1, 4))
            draw.line([(x1, y1), elbow, (x2, y2)], fill=c.copper, width=width)
            for px, py in ((x1, y1), (x2, y2)):
                r = width + 1
                draw.ellipse([px - r, py - r, px + r, py + r], fill=c.copper)

    def _silkscreen(self, draw: ImageDraw.ImageDraw, rng: np.random.Generator) -> None:
        draw.text((18, self.cfg.height - 22), f"PNL-{int(rng.integers(1000, 9999))}",
                  fill=(235, 235, 235))

    # ---- component layout ----------------------------------------------

    def _layout(self, rng: np.random.Generator) -> list[Component]:
        comps = [
            Component("qfp", int(rng.integers(120, 180)), int(rng.integers(120, 180)),
                      110, 110, "U1"),
            Component("qfp", int(rng.integers(330, 380)), int(rng.integers(70, 120)),
                      70, 50, "U2"),
        ]
        for i in range(6):
            comps.append(Component("resistor", 60 + i * 44, 410, 32, 16, f"R{i + 1}"))
        return comps

    def _plan_defects(self, comps: list[Component], rng: np.random.Generator) -> dict[int, int]:
        # Sample the defect class first, uniformly, then assign a component that
        # can host it. Only QFPs can show misalignment, bridges or reversed
        # polarity; a chip resistor can only go missing. Sampling class-first
        # keeps the four classes roughly balanced regardless of how many
        # resistors sit on the board.
        if rng.random() < self.cfg.defect_free_ratio:
            return {}

        qfp = [i for i, c in enumerate(comps) if c.kind == "qfp"]
        other = [i for i, c in enumerate(comps) if c.kind != "qfp"]

        n = int(rng.integers(1, self.cfg.max_defects + 1))
        plan: dict[int, int] = {}
        used: set[int] = set()
        for _ in range(n):
            cls = int(rng.integers(0, 4))
            if cls == CLASS_IDS["missing_component"]:
                pool = [i for i in (other + qfp) if i not in used]
            else:
                pool = [i for i in qfp if i not in used]
            if not pool:
                continue
            idx = int(rng.choice(pool))
            used.add(idx)
            plan[idx] = cls
        return plan

    # ---- component rendering -------------------------------------------

    def _render_component(self, img, draw, comp, defect, rng) -> Label | None:
        if comp.kind == "qfp":
            return self._render_qfp(img, draw, comp, defect, rng)
        return self._render_resistor(draw, comp, defect)

    def _render_qfp(self, img, draw, comp, defect, rng) -> Label | None:
        c = self.cfg
        x, y, w, h = comp.x, comp.y, comp.w, comp.h

        # missing: land pattern is there, the chip never got placed.
        if defect == CLASS_IDS["missing_component"]:
            self._qfp_pads(draw, x, y, w, h)
            return Label(defect, _clip(comp.box, c.width, c.height))

        self._qfp_pads(draw, x, y, w, h)

        wrong_pol = defect == CLASS_IDS["wrong_polarity"]
        angle = int(rng.integers(-15, 16)) if defect == CLASS_IDS["misaligned_component"] else 0
        shift = (int(rng.integers(-6, 7)), int(rng.integers(-6, 7))) \
            if defect == CLASS_IDS["misaligned_component"] else (0, 0)

        chip = Image.new("RGBA", (w + 40, h + 40), (0, 0, 0, 0))
        cd = ImageDraw.Draw(chip)
        bx, by = 20, 20
        cd.rectangle([bx, by, bx + w, by + h], fill=c.ic_body, outline=(55, 55, 55))
        for i in range(bx + 6, bx + w - 6, 10):
            cd.line([(i, by), (i, by - 6)], fill=c.silver, width=3)
            cd.line([(i, by + h), (i, by + h + 6)], fill=c.silver, width=3)
        for i in range(by + 6, by + h - 6, 10):
            cd.line([(bx, i), (bx - 6, i)], fill=c.silver, width=3)
            cd.line([(bx + w, i), (bx + w + 6, i)], fill=c.silver, width=3)

        # Pin-1 marker. A good board keeps it top-left; wrong_polarity flips it
        # to the opposite corner as if the part were rotated 180 degrees.
        if wrong_pol:
            cd.ellipse([bx + w - 12, by + h - 12, bx + w - 4, by + h - 4], fill=(150, 150, 150))
        else:
            cd.ellipse([bx + 4, by + 4, bx + 12, by + 12], fill=(150, 150, 150))

        if angle:
            chip = chip.rotate(angle, resample=Image.BILINEAR)
        img.paste(chip, (x - 20 + shift[0], y - 20 + shift[1]), chip)

        if defect == CLASS_IDS["solder_bridge"]:
            box = self._solder_bridge(draw, comp, rng)
            return Label(defect, _clip(box, c.width, c.height))
        if defect in (CLASS_IDS["misaligned_component"], CLASS_IDS["wrong_polarity"]):
            return Label(defect, _clip(comp.box, c.width, c.height))
        return None

    def _qfp_pads(self, draw, x, y, w, h) -> None:
        s = self.cfg.silver
        for i in range(x + 6, x + w - 6, 10):
            draw.rectangle([i - 2, y - 10, i + 2, y - 2], fill=s)
            draw.rectangle([i - 2, y + h + 2, i + 2, y + h + 10], fill=s)
        for i in range(y + 6, y + h - 6, 10):
            draw.rectangle([x - 10, i - 2, x - 2, i + 2], fill=s)
            draw.rectangle([x + w + 2, i - 2, x + w + 10, i + 2], fill=s)

    def _solder_bridge(self, draw, comp, rng) -> tuple[int, int, int, int]:
        # A blob of solder shorting two neighbouring pins on the bottom edge.
        x, y, w, h = comp.x, comp.y, comp.w, comp.h
        pins = list(range(x + 6, x + w - 16, 10))
        i = int(rng.choice(pins)) if pins else x + 6
        y0 = y + h + 2
        draw.rounded_rectangle([i - 3, y0, i + 13, y0 + 8], radius=3, fill=(210, 210, 210))
        return (i - 4, y0 - 2, i + 14, y0 + 10)

    def _render_resistor(self, draw, comp, defect) -> Label | None:
        x, y, w, h = comp.x, comp.y, comp.w, comp.h
        s = self.cfg.silver
        draw.rectangle([x, y, x + 8, y + h], fill=s)
        draw.rectangle([x + w - 8, y, x + w, y + h], fill=s)
        if defect == CLASS_IDS["missing_component"]:
            return Label(defect, _clip(comp.box, self.cfg.width, self.cfg.height))
        draw.rectangle([x + 8, y + 2, x + w - 8, y + h - 2], fill=(30, 30, 30))
        return None


def _clip(box, w, h) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2))
