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
from pcb_aoi.inference.inspector import load_model  # noqa: E402

BOX_COLORS = {
    "missing_component": "#e53935",
    "misaligned_component": "#fb8c00",
    "solder_bridge": "#8e24aa",
    "wrong_polarity": "#fdd835",
}


def resolve_model_path() -> str | None:
    if "--model" in sys.argv[:-1]:
        return sys.argv[sys.argv.index("--model") + 1]
    if os.environ.get("MODEL_PATH"):
        return os.environ["MODEL_PATH"]
    if Path("model_path.txt").exists():
        return Path("model_path.txt").read_text(encoding="utf-8").strip()
    return None


@st.cache_resource
def cached_model(path: str, modified: float):
    """One copy of the weights per file version. The threshold isn't part of the key:
    it used to be, so every move of the slider loaded the model again."""
    return load_model(path)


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
    up = st.file_uploader("Board image", type=["png", "jpg", "jpeg", "bmp"])
    if not up:
        return
    try:
        image = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
    except OSError:
        st.error("REJECT — this file isn't a readable image")
        return
    res = inspector.inspect(image)

    gpio = SimulatedGpio()
    (gpio.fail_board if res.verdict == "FAIL" else gpio.pass_board)()

    left, right = st.columns(2)
    left.image(image, caption="input", width="stretch")
    right.image(draw_boxes(image, res.detections), caption="inspected", width="stretch")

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

    paths = collect_images(folder)[:limit] if Path(folder).is_dir() else []
    if not paths:
        st.warning(f"no images in {folder}")
        return

    results = [(path, inspector.inspect_file(path)) for path in paths]
    verdicts = Counter(res.verdict for _, res in results)
    tally = Counter(det.name for _, res in results for det in res.detections)
    latencies = [res.latency_ms for _, res in results if res.verdict != "ERROR"]

    n = len(results)
    columns = st.columns(5)
    columns[0].metric("Boards", n)
    columns[1].metric("Pass", verdicts["PASS"])
    columns[2].metric("Fail", verdicts["FAIL"])
    columns[3].metric("Unreadable", verdicts["ERROR"])
    columns[4].metric("Yield", f"{verdicts['PASS'] / n:.0%}")
    if latencies:
        st.caption(f"avg latency {sum(latencies) / len(latencies):.1f} ms")

    st.dataframe(
        [{"board": path.stem, "verdict": res.verdict,
          "defects": res.error or ", ".join(f"{d.name} {d.confidence:.0%}" for d in res.detections)}
         for path, res in results],
        width="stretch", hide_index=True)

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
    inspector = Inspector(model=cached_model(model_path, Path(model_path).stat().st_mtime), conf=conf)

    tab = st.sidebar.radio("View", ["Single", "Batch"])
    if tab == "Single":
        single_view(inspector)
    else:
        batch_view(inspector)


if __name__ == "__main__":
    main()
