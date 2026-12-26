# PCB AOI Inspection

An end-to-end automated optical inspection (AOI) pipeline for printed circuit
boards. It generates its own labelled training data, trains a YOLOv8 detector to
spot four common assembly defects, and runs each board through a pass/fail gate
with a simulated conveyor-reject signal and a JSON audit trail.

There is no real fab imagery here. Boards are drawn procedurally, which keeps the
whole thing reproducible and lets anyone regenerate the dataset from a seed. The
trade-off is that reported accuracy reflects the synthetic distribution, not a
real production line (see [Caveats](#caveats)).

## Why this exists

Optical inspection on an assembly line is a detection problem: given a board
image, find and classify anything that shouldn't be there, then decide whether
the board moves on or gets kicked off the belt. Real AOI datasets are proprietary
and expensive to label, which makes the problem hard to prototype against. This
project sidesteps that by drawing its own boards and defects, so the full loop —
data, model, verdict, reject signal, audit — can be built and tested from a clean
checkout with nothing but a seed.

## Defects

| id | class | what it looks like |
|----|-------|--------------------|
| 0 | `missing_component` | land pattern present, no part placed |
| 1 | `misaligned_component` | part tilted 4–15° or shifted 4–6 px off its pads; the label follows the part |
| 2 | `solder_bridge` | solder blob shorting two adjacent pins |
| 3 | `wrong_polarity` | pin-1 marker on the wrong corner |

## Pipeline

```
seed ─▶ BoardGenerator ─▶ synthetic board + defect boxes
                              │
                              ▼
                        YOLO dataset  (images/{train,val,test} + labels + data.yaml)
                              │
                              ▼
                        YOLOv8n train ─▶ best.pt + metrics.json
                              │
                              ▼
     board image ─▶ Inspector ─▶ detections ─▶ verdict (PASS/FAIL)
                                                   │
                                   ┌───────────────┼───────────────┐
                                   ▼               ▼               ▼
                             GPIO reject      audit.jsonl      yield summary
```

## Layout

```
src/pcb_aoi/
  synth/       procedural board generator + YOLO dataset writer
  train/       ultralytics training wrapper, writes metrics.json
  inference/   inspector, verdict logic, GPIO reject signal, audit log
  dashboard/   streamlit app (single + batch views)
tests/         pytest suite (generator, verdict, audit)
configs/       generation and training defaults
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Training uses `ultralytics`, which pulls in torch. On a CUDA box it will use the
GPU automatically; pass `--device cpu` to force CPU.

Installing the package puts three console scripts on your path:

| command | does |
|---------|------|
| `pcb-aoi-gen` | generate a YOLO dataset from the procedural generator |
| `pcb-aoi-train` | train the detector and write `metrics.json` |
| `pcb-aoi-inspect` | inspect a board or folder, log verdicts, print the yield |

## Usage

Generate a dataset:

```bash
pcb-aoi-gen --out dataset --count 500 --seed 0
```

All three commands take `--config configs/default.yaml`: each reads its own section
of the file, and flags on the command line win. An unknown key is an error.

The writer lays out a standard YOLO tree and a `data.yaml` pointing at it:

```
dataset/
  images/{train,val,test}/board_00000.png ...
  labels/{train,val,test}/board_00000.txt ...   # class cx cy w h (normalised)
  data.yaml
```

Train:

```bash
pcb-aoi-train --data dataset/data.yaml --model yolov8n.pt --epochs 50
```

Weights go to `runs/aoi/weights/best.pt` (`--project`/`--name` change that). Flip
augmentation is off, because mirroring a board turns a correct pin-1 corner into a
wrong one. Training drops a `metrics.json` next to the run so downstream tooling reads real
numbers instead of hand-copied ones. They are measured on the test split, which
neither training nor the choice of `best.pt` has seen:

```json
{
  "model": "yolov8n.pt",
  "epochs": 60,
  "imgsz": 256,
  "map50": 0.995,
  "map50_95": 0.88,
  "speed_ms": { "preprocess": 0.19, "inference": 20.7, "postprocess": 0.13 },
  "weights": "runs/aoi/weights/best.pt"
}
```

Batch inspect a folder (`.png`, `.jpg`, `.jpeg`, `.bmp`, any case) and print the yield summary.
A missing or empty folder is rejected before the model loads. An image that can't be
read is logged as `ERROR`, fires the reject line and counts against the yield; the rest
of the batch carries on. `--strict` exits with 1 unless every board passed:

```bash
pcb-aoi-inspect --model runs/aoi/weights/best.pt \
                --batch dataset/images/test \
                --audit audit.jsonl --conf 0.35
```

```
{'total': 24, 'pass': 12, 'fail': 12, 'yield_pct': 50.0,
 'avg_latency_ms': 49.1,
 'defects': {'solder_bridge': 6, 'missing_component': 5,
             'misaligned_component': 4, 'wrong_polarity': 2}}
```

Dashboard:

```bash
streamlit run src/pcb_aoi/dashboard/app.py -- --model runs/aoi/weights/best.pt
```

## Verdict logic

A board **fails** if any detection clears the confidence threshold (default
`0.35`); otherwise it **passes**. Only a pass releases the board: one that couldn't be
inspected (`ERROR`) is rejected too. The rule lives in a pure function so it is
trivial to test and to reason about:

```python
def decide_verdict(detections, conf_threshold=0.35):
    return "FAIL" if any(d.confidence >= conf_threshold for d in detections) else "PASS"
```

## Conveyor signalling

`inference/gpio.py` exposes a small backend interface. `SimulatedGpio` records
the reject line state (LOW on pass, HIGH on fail) so the pipeline runs anywhere;
`RaspberryPiGpio` drives a real BCM pin when `RPi.GPIO` is available. To move from a
laptop to a Pi wired to a reject arm, add `--gpio raspberrypi --gpio-pin 7`. The Pi
backend is tested against a stand-in `RPi.GPIO`, not on real hardware.

## Audit trail

Every inspected board is appended to a JSON-lines log — run id, board id, timestamp,
verdict, and every detection with its box and confidence. `summarize()` folds the
log into a yield report (pass/fail/error counts, yield %, average latency, and a defect
tally), over the whole log or a single run; the CLI prints the run it just did.

## Reproducibility

Board `i` of a dataset comes from `numpy.random.default_rng((seed, i))`, so the same
seed always produces the same boards, the same defects, and the same labels, and two
datasets with different seeds share no boards. Rebuilding into the same folder replaces
the boards of the previous run. The
defect class is sampled first and then assigned to a component that can host it,
which keeps the four classes roughly balanced regardless of how many resistors
sit on a board.

## Tests

```bash
pytest
```

The suite covers the generator (reproducibility, valid classes and boxes, clean
boards, YOLO normalisation, dataset layout) and the inference side (verdict logic,
GPIO state, audit round-trip and yield math).

## Caveats

- Metrics come from synthetic boards where defects are drawn deterministically,
  so a detector can separate them cleanly (mAP50 ≈ 0.99 after 60 epochs on a
  small set). Numbers are honest for this benchmark but do not transfer to real
  solder-paste imagery without domain adaptation and real labelled data.
- The generator models a handful of package types (QFP, chip resistors), not a
  full component library, and four defect classes, not the long tail a real line
  sees.
- There is no camera ingest, calibration, model registry, or drift monitoring —
  this is a self-contained reference pipeline, not a deployed line controller.

## License

MIT
