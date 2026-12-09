"""Streamlit front-end for the AOI line.

Run with:  streamlit run src/pcb_aoi/dashboard/app.py -- --model runs/aoi/weights/best.pt

Single-board and batch views share one Inspector. The model path comes from the
--model flag, a MODEL_PATH env var, or a model_path.txt file, whichever is found
first.
"""
from __future__ import annotations

import io
import os
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pcb_aoi.inference import Inspector, SimulatedGpio, collect_images  # noqa: E402

BOX_COLORS = {
    "missing_component": "#e53935",
    "misaligned_component": "#fb8c00",
    "solder_bridge": "#8e24aa",
    "wrong_polarity": "#fdd835",
}


def resolve_model_path() -> str | None:
    if "--model" in sys.argv:
        return sys.argv[sys.argv.index("--model") + 1]
    if os.environ.get("MODEL_PATH"):
        return os.environ["MODEL_PATH"]
    if Path("model_path.txt").exists():
        return Path("model_path.txt").read_text().strip()
    return None


@st.cache_resource
def load_inspector(path: str, conf: float) -> Inspector:
    return Inspector(path, conf=conf)


def draw_boxes(image: Image.Image, detections) -> Image.Image:
    canvas = image.convert("RGB").copy()
    d = ImageDraw.Draw(canvas)
    for det in detections:
        color = BOX_COLORS.get(det.name, "#e53935")
        d.rectangle(det.box, outline=color, width=3)
        d.text((det.box[0], max(det.box[1] - 12, 2)),
               f"{det.name} {det.confidence:.0%}", fill=color)
    return canvas


def single_view(inspector: Inspector):
    st.subheader("Single board")
    up = st.file_uploader("Board image", type=["png", "jpg", "jpeg"])
    if not up:
        return
    image = Image.open(io.BytesIO(up.read())).convert("RGB")
    res = inspector.inspect(image)

    gpio = SimulatedGpio()
    (gpio.fail_board if res.verdict == "FAIL" else gpio.pass_board)()

    left, right = st.columns(2)
    left.image(image, caption="input", use_container_width=True)
    right.image(draw_boxes(image, res.detections), caption="inspected", use_container_width=True)

    if res.verdict == "PASS":
        st.success(f"PASS — no defects — {res.latency_ms} ms — GPIO {gpio.state}")
    else:
        st.error(f"FAIL — {len(res.detections)} defect(s) — {res.latency_ms} ms — GPIO {gpio.state}")
        for det in res.detections:
            st.write(f"- {det.name.replace('_', ' ')} · {det.confidence:.1%} · {det.box}")


def batch_view(inspector: Inspector):
    st.subheader("Batch")
    folder = st.text_input("Folder of board images", "dataset/images/test")
    limit = st.slider("Boards", 5, 100, 20, step=5)
    if not st.button("Run batch"):
        return

    paths = collect_images(folder)[:limit]
    if not paths:
        st.warning(f"no images in {folder}")
        return

    passed = 0
    tally: Counter = Counter()
    latencies = []
    for path in paths:
        res = inspector.inspect(str(path))
        latencies.append(res.latency_ms)
        if res.verdict == "PASS":
            passed += 1
        for det in res.detections:
            tally[det.name] += 1

    n = len(paths)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Boards", n)
    c2.metric("Pass", passed)
    c3.metric("Fail", n - passed)
    c4.metric("Yield", f"{passed / n:.0%}")
    st.caption(f"avg latency {sum(latencies) / n:.1f} ms")

    if tally:
        st.bar_chart({k: v for k, v in tally.most_common()})


def main():
    st.set_page_config(page_title="PCB AOI", layout="wide")
    st.title("PCB AOI inspector")

    model_path = resolve_model_path()
    if not model_path or not Path(model_path).exists():
        st.error("model not found — pass --model <best.pt> or set MODEL_PATH")
        st.stop()

    conf = st.sidebar.slider("Confidence", 0.10, 0.90, 0.35, 0.05)
    inspector = load_inspector(model_path, conf)

    tab = st.sidebar.radio("View", ["Single", "Batch"])
    if tab == "Single":
        single_view(inspector)
    else:
        batch_view(inspector)


main()
