"""Append-only inspection audit trail and yield reporting."""
from __future__ import annotations

import json
from pathlib import Path


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, result, board_id: str) -> dict:
        entry = {
            "board_id": board_id,
            "timestamp": result.timestamp,
            "verdict": result.verdict,
            "defect_count": len(result.detections),
            "latency_ms": result.latency_ms,
            "detections": [
                {"defect": d.name, "confidence": round(d.confidence, 4), "box": list(d.box)}
                for d in result.detections
            ],
        }
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry


def summarize(path: str | Path) -> dict:
    path = Path(path)
    total = passed = failed = 0
    defect_tally: dict[str, int] = {}
    latencies: list[float] = []

    lines = path.read_text().splitlines() if path.exists() else []
    for line in lines:
        if not line.strip():
            continue
        e = json.loads(line)
        total += 1
        if e["verdict"] == "PASS":
            passed += 1
        else:
            failed += 1
        latencies.append(e.get("latency_ms", 0.0))
        for det in e.get("detections", []):
            defect_tally[det["defect"]] = defect_tally.get(det["defect"], 0) + 1

    yield_pct = (passed / total * 100) if total else 0.0
    avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
    return {
        "total": total,
        "pass": passed,
        "fail": failed,
        "yield_pct": round(yield_pct, 2),
        "avg_latency_ms": round(avg_latency, 2),
        "defects": dict(sorted(defect_tally.items(), key=lambda kv: -kv[1])),
    }
