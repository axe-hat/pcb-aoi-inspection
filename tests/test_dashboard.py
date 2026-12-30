"""The Streamlit dashboard, run headless with a stand-in detector."""
from pathlib import Path

import pytest
from conftest import GroundTruthModel

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from pcb_aoi.inference import inspector  # noqa: E402
from pcb_aoi.synth.dataset import build_dataset  # noqa: E402

APP = str(Path(__file__).parents[1] / "src" / "pcb_aoi" / "dashboard" / "app.py")


@pytest.fixture
def line(tmp_path, monkeypatch):
    """A folder of boards, a fake weights file and a count of model loads."""
    import streamlit as st
    st.cache_resource.clear()
    build_dataset(tmp_path, count=20, seed=7)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    loads = []

    def fake_load(path):
        loads.append(path)
        return GroundTruthModel(tmp_path / "labels" / "train", 512, 512)

    monkeypatch.setattr(inspector, "load_model", fake_load)
    monkeypatch.setenv("MODEL_PATH", str(weights))
    monkeypatch.chdir(tmp_path)
    return tmp_path, loads


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def _run_batch(at, folder):
    at.sidebar.radio[0].set_value("Batch").run()
    at.text_input[0].set_value(str(folder)).run()
    at.button[0].click().run()
    assert not at.exception
    return at


def test_batch_view_counts_every_verdict(line):
    root, _ = line
    images = root / "images" / "train"
    (images / "zz_broken.png").write_bytes(b"not an image")
    bad = sum(1 for t in (root / "labels" / "train").glob("*.txt") if t.read_text().strip())
    good = 16 - bad

    at = _run_batch(AppTest.from_file(APP, default_timeout=30).run(), images)
    assert _metrics(at) == {"Boards": "17", "Pass": str(good), "Fail": str(bad),
                            "Unreadable": "1", "Yield": f"{good / 17:.0%}"}
    table = at.dataframe[0].value
    assert list(table["verdict"]).count("FAIL") == bad
    assert table.iloc[-1]["verdict"] == "ERROR"


def test_moving_the_threshold_does_not_reload_the_model(line):
    root, loads = line
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = _run_batch(at, root / "images" / "train")
    before = _metrics(at)["Fail"]
    at.sidebar.slider[0].set_value(0.9).run()
    at.button[0].click().run()
    assert _metrics(at)["Fail"] == before  # the stand-in reports 0.9, which still counts
    assert len(loads) == 1


def test_missing_folder_is_a_warning(line):
    at = _run_batch(AppTest.from_file(APP, default_timeout=30).run(), "no/such/folder")
    assert "no images" in at.warning[0].value


def test_missing_model_is_explained(line, monkeypatch):
    root, _ = line
    monkeypatch.setenv("MODEL_PATH", str(root / "gone.pt"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception and "model not found" in at.error[0].value


def test_single_view_rejects_unreadable_and_marks_defects(line, monkeypatch):
    root, _ = line
    bad = next(t for t in sorted((root / "labels" / "train").glob("*.txt")) if t.read_text().strip())
    board = root / "images" / "train" / f"{bad.stem}.png"
    truth = GroundTruthModel(bad.parent, 512, 512)
    # An upload reaches the model as an image, not a path, so point the stand-in at the board.
    monkeypatch.setattr(inspector, "load_model", lambda path: lambda image, **kw: truth(board, **kw))

    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.file_uploader[0].upload("broken.png", b"not an image", "image/png").run()
    assert not at.exception and "REJECT" in at.error[0].value
    at.file_uploader[0].upload(board.name, board.read_bytes(), "image/png").run()
    assert not at.exception and at.error[0].value.startswith("FAIL")
