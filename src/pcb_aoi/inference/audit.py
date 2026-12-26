"""Append-only inspection audit trail and yield reporting."""
from __future__ import annotations

import json
import uuid
from pathlib import Path


class AuditLog:
    """Appends one JSON line per board. ``run_id`` tells one run's boards from another's."""

    def __init__(self, path: str | Path, run_id: str | None = None):
        self.path = Path(path)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, result, board_id: str) -> dict:
        entry = {
            "run_id": self.run_id,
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
        if result.error:
            entry["error"] = result.error
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry


def summarize(path: str | Path, run_id: str | None = None) -> dict:
    """Yield report over the whole log, or over one run of it.

    Boards that couldn't be inspected count as ``error`` and against the yield:
    they were rejected. A line cut short by a crash or power loss is skipped and
    counted, so one bad line can't make the rest of the trail unreadable.
    """
    path = Path(path)
    total = passed = failed = errors = bad_lines = 0
    defect_tally: dict[str, int] = {}
    latencies: list[float] = []

    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for line in lines:
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            verdict = e["verdict"]
        except (ValueError, KeyError, TypeError):
            bad_lines += 1
            continue
        if run_id is not None and e.get("run_id") != run_id:
            continue
        total += 1
        if verdict == "ERROR":
            errors += 1
            continue
        if verdict == "PASS":
            passed += 1
        else:
            failed += 1
        latencies.append(e.get("latency_ms", 0.0))
        for det in e.get("detections", []):
            defect_tally[det["defect"]] = defect_tally.get(det["defect"], 0) + 1

    yield_pct = (passed / total * 100) if total else 0.0
    avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
    report = {
        "total": total,
        "pass": passed,
        "fail": failed,
        "error": errors,
        "yield_pct": round(yield_pct, 2),
        "avg_latency_ms": round(avg_latency, 2),
        "defects": dict(sorted(defect_tally.items(), key=lambda kv: -kv[1])),
    }
    if bad_lines:
        report["unreadable_lines"] = bad_lines
    return report
