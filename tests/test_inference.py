from pcb_aoi.inference import AuditLog, SimulatedGpio, decide_verdict, summarize
from pcb_aoi.inference.inspector import Detection, InspectionResult


def _det(name, conf, box=(0, 0, 10, 10)):
    return Detection(name, conf, box)


def test_verdict_pass_when_below_threshold():
    dets = [_det("solder_bridge", 0.2)]
    assert decide_verdict(dets, conf_threshold=0.35) == "PASS"


def test_verdict_fail_when_any_above_threshold():
    dets = [_det("missing_component", 0.1), _det("wrong_polarity", 0.9)]
    assert decide_verdict(dets, conf_threshold=0.35) == "FAIL"


def test_empty_board_passes():
    assert decide_verdict([], 0.35) == "PASS"


def test_gpio_states():
    g = SimulatedGpio()
    g.pass_board()
    assert g.state == "LOW"
    g.fail_board()
    assert g.state == "HIGH"


def test_audit_roundtrip_and_yield(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.record(InspectionResult("PASS", [], 5.0, "t1"), "b1")
    log.record(InspectionResult("FAIL", [_det("solder_bridge", 0.8)], 6.0, "t2"), "b2")
    log.record(InspectionResult("FAIL", [_det("missing_component", 0.7)], 7.0, "t3"), "b3")

    s = summarize(tmp_path / "audit.jsonl")
    assert s["total"] == 3
    assert s["pass"] == 1 and s["fail"] == 2
    assert s["yield_pct"] == round(1 / 3 * 100, 2)
    assert s["defects"]["solder_bridge"] == 1
    assert s["avg_latency_ms"] == 6.0
