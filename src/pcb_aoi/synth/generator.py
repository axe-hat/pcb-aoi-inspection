"""Procedural PCB renderer.

Each board gets its own colour, layout, parts and lighting from a seeded RNG,
and zero or more assembly defects. The generator hands back the picture plus the
pixel box of whatever went wrong, which the dataset writer turns into YOLO labels.

What makes something a defect is always visible on the board itself, never its
position in the picture. In particular the pin-1 dot of a chip is compared with the
dot printed on the board, as an inspector would, so turning or mirroring a board
doesn't change whether it is good.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .camera import expose, project, sample_view, warp
from .config import CLASS_IDS, MASKS, UNSEEN_MASKS, GenConfig

MISSING, MISALIGNED, BRIDGE, POLARITY = (CLASS_IDS[n] for n in (
    "missing_component", "misaligned_component", "solder_bridge", "wrong_polarity"))

PIN_PITCH = 10
EDGE = 34        # parts keep this far from the board edge, so the camera never cuts them off
CHIP_GAP = 26    # room around a chip for its pads and the printed pin-1 dot
PASSIVE_GAP = 9
MARK = 22        # half the size of the box around a wrong pin-1 dot: reaches both dots


@dataclass
class Label:
    cls: int
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


@dataclass
class Component:
    kind: str  # "chip" or "passive"
    x: int
    y: int
    w: int
    h: int
    pin1: int = 0  # corner of pin 1: 0 top-left, then clockwise (chips only)
    body: tuple[int, int, int] = (25, 25, 25)

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


@dataclass
class Style:
    mask: tuple[int, int, int]
    trace: tuple[int, int, int]
    silk: tuple[int, int, int]
    solder: tuple[int, int, int]
    background: tuple[int, int, int]


class BoardGenerator:
    def __init__(self, cfg: GenConfig | None = None):
        self.cfg = cfg or GenConfig()

    def sample(self, seed: int | Sequence[int]) -> tuple[Image.Image, list[Label]]:
        """Draw one board. A sequence such as (dataset_seed, index) is a valid seed."""
        c = self.cfg
        rng = np.random.default_rng(seed)
        style = self._style(rng)
        img = self._substrate(style, rng)
        draw = ImageDraw.Draw(img)
        components = self._layout(rng)
        self._traces(draw, components, style, rng)
        self._silkscreen(draw, components, style, rng)
        plan = self._plan_defects(components, rng)

        outlines = []  # (class, corner points on the board)
        for idx, comp in enumerate(components):
            outline = self._render(img, draw, comp, plan.get(idx), style, rng)
            if outline is not None:
                outlines.append((plan[idx], outline))

        view = sample_view(rng, c.width, c.height, c.camera)
        if c.camera:
            img = warp(img, view, style.background)
            img = expose(img, rng, c.camera)
        return img, [Label(cls, _bounds(project(view, pts), c.width, c.height))
                     for cls, pts in outlines]

    # ---- board ------------------------------------------------------------

    def _style(self, rng) -> Style:
        palette = {**MASKS, **UNSEEN_MASKS}
        mask = np.array(palette[str(rng.choice(self.cfg.masks))]) + rng.integers(-12, 13, size=3)
        mask = np.clip(mask, 0, 255)
        light_board = mask.mean() > 140
        # Traces run under the mask: the board's own colour, a little lighter or darker.
        trace = np.clip(mask * (0.86 if light_board else rng.uniform(1.25, 1.6)) + 6, 0, 255)
        silk = (35, 35, 35) if light_board else (232, 232, 226)
        # Solder must stand out from the board, or a missing part or a bridge would be
        # labelled but invisible. On a white board it looks grey.
        tin = int(rng.integers(105, 150) if light_board else rng.integers(165, 225))
        return Style(_rgb(mask), _rgb(trace), silk, _rgb((tin, tin, tin - int(rng.integers(0, 14)))),
                     _rgb(rng.integers(20, 110, size=3)))

    def _substrate(self, style: Style, rng) -> Image.Image:
        c = self.cfg
        noise = rng.normal(0, rng.uniform(1, 7), size=(c.height, c.width, 1))
        arr = np.clip(np.array(style.mask) + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(np.broadcast_to(arr, (c.height, c.width, 3)).copy())

    def _traces(self, draw, comps: list[Component], style: Style, rng) -> None:
        c = self.cfg

        def near_part(x, y, room=20):
            return any(p.x - room < x < p.x + p.w + room and p.y - room < y < p.y + p.h + room for p in comps)

        for _ in range(int(rng.integers(25, 60))):
            x1, y1 = int(rng.integers(0, c.width)), int(rng.integers(0, c.height))
            x2, y2 = (v + int(rng.integers(-110, 111)) for v in (x1, y1))
            elbow = (x2, y1) if rng.random() < 0.5 else (x1, y2)
            width = int(rng.integers(1, 5))
            draw.line([(x1, y1), elbow, (x2, y2)], fill=style.trace, width=width)
            # A via: an exposed ring of solder around a hole. Never at a part, where it
            # could pass for a bridge between two pins or for the printed pin-1 dot.
            if rng.random() < 0.5 and not near_part(x2, y2):
                r = int(rng.integers(3, 6))
                draw.ellipse([x2 - r, y2 - r, x2 + r, y2 + r], fill=style.solder)
                draw.ellipse([x2 - r + 2, y2 - r + 2, x2 + r - 2, y2 + r - 2], fill=(20, 20, 20))

    def _silkscreen(self, draw, comps: list[Component], style: Style, rng) -> None:
        """Printed on the board before assembly, so it is there whether or not the part is."""
        for comp in comps:
            if comp.kind == "chip":
                x, y = _corner(comp, comp.pin1, -14)
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=style.silk)
            else:
                draw.rectangle([comp.x - 4, comp.y - 4, comp.x + comp.w + 4, comp.y + comp.h + 4],
                               outline=style.silk)
        draw.text((12, self.cfg.height - 20), f"PNL-{int(rng.integers(1000, 9999))}", fill=style.silk)

    # ---- layout -----------------------------------------------------------

    def _layout(self, rng) -> list[Component]:
        comps: list[Component] = []
        taken: list[tuple[float, float, float, float]] = []
        for _ in range(int(rng.integers(1, 4))):
            w, h = (int(v) * PIN_PITCH for v in rng.integers(5, 13, size=2))
            spot = self._free_spot(w, h, CHIP_GAP, taken, rng)
            if spot:
                shade = int(rng.integers(15, 52))
                comps.append(Component("chip", *spot, w, h, int(rng.integers(0, 4)), (shade,) * 3))
        for _ in range(int(rng.integers(1, 4))):
            length, width = int(rng.integers(28, 41)), int(rng.integers(14, 21))
            count, upright = int(rng.integers(2, 7)), rng.random() < 0.5
            w, h = (width, length) if upright else (length, width)
            pitch = (w if upright else h) + int(rng.integers(14, 24))
            row_w, row_h = (w + pitch * (count - 1), h) if upright else (w, h + pitch * (count - 1))
            spot = self._free_spot(row_w, row_h, PASSIVE_GAP, taken, rng)
            if not spot:
                continue
            # Resistors are black, ceramic capacitors tan.
            body = (28, 28, 30) if rng.random() < 0.5 else (168, 132, 92)
            for i in range(count):
                x, y = spot[0] + (pitch * i if upright else 0), spot[1] + (0 if upright else pitch * i)
                comps.append(Component("passive", x, y, w, h, body=body))
        return comps

    def _free_spot(self, w, h, gap, taken, rng) -> tuple[int, int] | None:
        c = self.cfg
        for _ in range(60):
            x = int(rng.integers(EDGE, c.width - EDGE - w))
            y = int(rng.integers(EDGE, c.height - EDGE - h))
            box = (x - gap, y - gap, x + w + gap, y + h + gap)
            if all(box[2] <= t[0] or t[2] <= box[0] or box[3] <= t[1] or t[3] <= box[1] for t in taken):
                taken.append(box)
                return x, y
        return None

    def _plan_defects(self, comps: list[Component], rng) -> dict[int, int]:
        # The class is drawn first, then a part that can have it: only chips have pins to
        # bridge and a polarity. That keeps the four classes balanced however many small
        # parts a board carries.
        if rng.random() < self.cfg.defect_free_ratio:
            return {}
        plan: dict[int, int] = {}
        for _ in range(int(rng.integers(1, self.cfg.max_defects + 1))):
            cls = int(rng.integers(0, len(CLASS_IDS)))
            kind = str(rng.choice(["chip", "passive"])) if cls in (MISSING, MISALIGNED) else "chip"
            free = [i for i in range(len(comps)) if i not in plan]
            pool = [i for i in free if comps[i].kind == kind] or (
                free if cls in (MISSING, MISALIGNED) else [])
            if pool:
                plan[int(rng.choice(pool))] = cls
        return plan

    # ---- parts ------------------------------------------------------------

    def _render(self, img, draw, comp: Component, defect, style: Style, rng):
        """Draw one part. Returns the corners of the defect's box, if it has one."""
        self._pads(draw, comp, style)
        if defect == MISSING:
            return _rect(comp.x, comp.y, comp.x + comp.w, comp.y + comp.h)

        angle, shift = self._placement(rng, defect == MISALIGNED, comp.kind)
        pin1 = comp.pin1
        if defect == POLARITY:
            # Turned around, or for a square chip also by a quarter.
            pin1 = (pin1 + int(rng.choice([1, 2, 3] if comp.w == comp.h else [2]))) % 4
        part = self._chip(comp, pin1, style) if comp.kind == "chip" else self._passive(comp, style)
        part = part.rotate(-angle, resample=Image.Resampling.BICUBIC)
        cx, cy = comp.centre
        img.paste(part, (round(cx - part.width / 2 + shift[0]), round(cy - part.height / 2 + shift[1])), part)

        if defect == BRIDGE:
            return self._bridge(draw, comp, style, rng)
        if defect == MISALIGNED:
            return _moved(comp, angle, shift)  # where the part is, not where it should be
        if defect == POLARITY:
            # The corner with the chip's dot, where the printed one is missing. That is all
            # there is to see: with a box around the whole chip, which looks perfectly good
            # otherwise, the detector only ever guessed.
            x, y = _corner(comp, pin1, 0)
            return _rect(x - MARK, y - MARK, x + MARK, y + MARK)
        return None

    def _placement(self, rng, misaligned: bool, kind: str) -> tuple[float, tuple[float, float]]:
        """Tilt and shift of a part: within tolerance, or clearly outside it."""
        c = self.cfg
        if not misaligned:
            return (float(rng.uniform(-c.tolerance_tilt, c.tolerance_tilt)),
                    tuple(float(v) for v in rng.uniform(-c.tolerance_shift, c.tolerance_shift, size=2)))
        # A few degrees barely move the ends of a small part, so it needs more tilt to count.
        min_tilt = c.min_tilt if kind == "chip" else min(2 * c.min_tilt, c.max_tilt)
        while True:
            angle = float(rng.uniform(-c.max_tilt, c.max_tilt))
            dx, dy = (float(v) for v in rng.uniform(-c.max_shift, c.max_shift, size=2))
            if abs(angle) >= min_tilt or max(abs(dx), abs(dy)) >= c.min_shift:
                return angle, (dx, dy)

    def _pads(self, draw, comp: Component, style: Style) -> None:
        if comp.kind == "chip":
            for box in _pin_boxes(comp):
                draw.rectangle(box, fill=style.solder)
        elif comp.w >= comp.h:
            draw.rectangle([comp.x - 2, comp.y, comp.x + 8, comp.y + comp.h], fill=style.solder)
            draw.rectangle([comp.x + comp.w - 8, comp.y, comp.x + comp.w + 2, comp.y + comp.h],
                           fill=style.solder)
        else:
            draw.rectangle([comp.x, comp.y - 2, comp.x + comp.w, comp.y + 8], fill=style.solder)
            draw.rectangle([comp.x, comp.y + comp.h - 8, comp.x + comp.w, comp.y + comp.h + 2],
                           fill=style.solder)

    def _chip(self, comp: Component, pin1: int, style: Style) -> Image.Image:
        pad = 24
        part = Image.new("RGBA", (comp.w + 2 * pad, comp.h + 2 * pad), (*comp.body, 0))
        d = ImageDraw.Draw(part)
        local = Component("chip", pad, pad, comp.w, comp.h)
        lead = _rgb(np.array(style.solder) * 0.88)
        for x1, y1, x2, y2 in _pin_boxes(local, near=0, far=7):
            d.rectangle([x1 + 1, y1, x2 - 1, y2] if x2 - x1 < y2 - y1 else [x1, y1 + 1, x2, y2 - 1],
                        fill=lead)
        d.rectangle([pad, pad, pad + comp.w, pad + comp.h], fill=comp.body,
                    outline=_rgb(np.array(comp.body) + 28))
        x, y = _corner(local, pin1, 9)
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=_rgb(np.array(comp.body) + 115))
        return part

    def _passive(self, comp: Component, style: Style) -> Image.Image:
        pad = 12
        part = Image.new("RGBA", (comp.w + 2 * pad, comp.h + 2 * pad), (*comp.body, 0))
        d = ImageDraw.Draw(part)
        x1, y1, x2, y2 = pad, pad, pad + comp.w, pad + comp.h
        d.rectangle([x1, y1, x2, y2], fill=_rgb(np.array(style.solder) * 0.92))  # metal ends
        inset = (6, 0) if comp.w >= comp.h else (0, 6)
        d.rectangle([x1 + inset[0], y1 + inset[1], x2 - inset[0], y2 - inset[1]], fill=comp.body)
        return part

    def _bridge(self, draw, comp: Component, style: Style, rng):
        """Solder joining two or three neighbouring pins, on any side of the chip."""
        pins = _pin_boxes(comp)
        sides = {}
        for box in pins:
            upright = box[2] - box[0] < box[3] - box[1]
            sides.setdefault((upright, box[1] if upright else box[0]), []).append(box)
        side = list(sides.values())[int(rng.integers(0, len(sides)))]
        span = int(rng.integers(1, min(3, len(side))))
        i = int(rng.integers(0, len(side) - span))
        a, b = side[i], side[i + span]
        x1, y1, x2, y2 = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
        # Somewhere along the pins, and not always over their whole length.
        if a[2] - a[0] < a[3] - a[1]:
            y1, y2 = y1 + int(rng.integers(0, 3)), y2 - int(rng.integers(0, 3))
        else:
            x1, x2 = x1 + int(rng.integers(0, 3)), x2 - int(rng.integers(0, 3))
        tone = _rgb(np.array(style.solder) + int(rng.integers(-8, 16)))
        draw.rounded_rectangle([x1, y1, x2, y2], radius=3, fill=tone)
        return _rect(x1 - 1, y1 - 1, x2 + 1, y2 + 1)


# ---- geometry --------------------------------------------------------------

def _rgb(values) -> tuple[int, int, int]:
    return tuple(int(v) for v in np.clip(values, 0, 255))


def _rect(x1, y1, x2, y2) -> list[tuple[float, float]]:
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def _corner(comp: Component, corner: int, inset: float) -> tuple[float, float]:
    """A point near a corner of the part: inside it, or outside with a negative inset."""
    left, top = corner in (0, 3), corner in (0, 1)
    return (comp.x + inset if left else comp.x + comp.w - inset,
            comp.y + inset if top else comp.y + comp.h - inset)


def _pin_boxes(comp: Component, near: int = 2, far: int = 10) -> list[tuple[int, int, int, int]]:
    """Pads around a chip, from ``near`` to ``far`` pixels off its body."""
    x, y, w, h = comp.x, comp.y, comp.w, comp.h
    boxes = []
    for i in range(x + 10, x + w - 5, PIN_PITCH):
        boxes += [(i - 2, y - far, i + 2, y - near), (i - 2, y + h + near, i + 2, y + h + far)]
    for i in range(y + 10, y + h - 5, PIN_PITCH):
        boxes += [(x - far, i - 2, x - near, i + 2), (x + w + near, i - 2, x + w + far, i + 2)]
    return boxes


def _moved(comp: Component, angle: float, shift) -> list[tuple[float, float]]:
    """Corners of a part after turning it clockwise about its centre and shifting it."""
    a = math.radians(angle)
    cx, cy = comp.centre
    return [(cx + shift[0] + dx * math.cos(a) - dy * math.sin(a),
             cy + shift[1] + dx * math.sin(a) + dy * math.cos(a))
            for dx, dy in _rect(-comp.w / 2, -comp.h / 2, comp.w / 2, comp.h / 2)]


def _bounds(points, width: int, height: int) -> tuple[int, int, int, int]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return (max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
            min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys))))
