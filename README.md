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
| 1 | `misaligned_component` | part tilted 5–15° (small parts 10–15°) or shifted 5–8 px; the box follows the part |
| 2 | `solder_bridge` | solder joining two or three neighbouring pins, on any side |
| 3 | `wrong_polarity` | the chip's pin-1 dot isn't at the dot printed on the board; the box marks the chip's dot |

## The boards

A detector learns whatever makes its training pictures easy. In the first version of this
project every board had the same layout, colour and light, and the result looked perfect
(mAP50 1.0) for the wrong reason: a few fixed pixel rules with no learning caught 97% of
the bad boards, and turning the camera by 3° made the detector reject every good one. So
now each board gets its own

- solder-mask colour (six, plus purple, which is kept out of training as a test),
- layout: one to three chips and up to three rows of resistors or capacitors, of varying
  size and direction, over random traces and vias,
- placement tolerance: good parts are also slightly off (up to 1.5° and 1.5 px), so the
  detector has to learn how much is too much,
- camera: up to 5° of rotation, zoom, shift and perspective,
- light and sensor: brightness, uneven light, colour cast, blur, noise, JPEG.

What makes something a defect is always visible on the board itself. Polarity is judged
against the dot printed on the board, as an inspector would, so a board may lie any way
round. `--camera 0` gives flat scans and `--masks` picks the colours.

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
  synth/       procedural board generator, camera model, YOLO dataset writer
  train/       ultralytics training wrapper, writes metrics.json
  inference/   inspector, verdict logic, GPIO reject signal, audit log
  evaluation.py  escape and false-reject rates, threshold picking
  settings.py    --config support for every command
  dashboard/   streamlit app (single + batch views)
tests/         pytest suite, with a stand-in detector (no weights needed)
configs/       generation and training defaults
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Training uses `ultralytics`, which pulls in torch. On a CUDA box it will use the
GPU automatically; pass `--device cpu` to force CPU.

Installing the package puts four console scripts on your path:

| command | does |
|---------|------|
| `pcb-aoi-gen` | generate a YOLO dataset from the procedural generator |
| `pcb-aoi-train` | train the detector and write `metrics.json` |
| `pcb-aoi-eval` | score it per board: escapes and false rejects |
| `pcb-aoi-inspect` | inspect a board or folder, log verdicts, print the yield |

## Usage

Generate a dataset:

```bash
pcb-aoi-gen --config configs/default.yaml --out dataset
```

That is 2000 boards, drawn by several processes in about a minute. All four commands
take `--config configs/default.yaml`: each reads its own section of the file, and flags on
the command line win. An unknown key is an error.

The writer lays out a standard YOLO tree and a `data.yaml` pointing at it:

```
dataset/
  images/{train,val,test}/board_00000.png ...
  labels/{train,val,test}/board_00000.txt ...   # class cx cy w h (normalised)
  data.yaml
```

Train:

```bash
pcb-aoi-train --config configs/default.yaml --data dataset/data.yaml
```

Weights go to `runs/aoi/weights/best.pt` (`--project`/`--name` change that). `--cache`
keeps the images in memory, which helps on a CPU. Training drops a `metrics.json` next to
the run so downstream tooling reads real numbers instead of hand-copied ones. They are
measured on the test split, which neither training nor the choice of `best.pt` has seen:

```json
{
  "model": "yolov8n.pt",
  "epochs": 30,
  "imgsz": 512,
  "seed": 0,
  "split": "test",
  "map50": 1.0,
  "map50_95": 0.8331,
  "speed_ms": {
    "preprocess": 0.322,
    "inference": 22.373,
    "loss": 0.0,
    "postprocess": 0.191
  },
  "weights": "runs/aoi/weights/best.pt"
}
```

Evaluate. mAP scores boxes; a line cares how many bad boards get through (escapes) and
how many good ones are thrown out (false rejects). `--tune` picks the confidence
threshold on the val split, and the report is always on a different split:

```bash
pcb-aoi-eval --model runs/aoi/weights/best.pt --data dataset/data.yaml --tune --out eval.json
```

`--robustness` repeats the test with the pictures changed: darker, out of focus, noisier,
rotated and so on. `--max-escape-rate 0.01` turns the command into a release gate (exit code
1 when exceeded). Rates come with a 95% interval, because small test sets prove little: 0
escapes in 26 boards still allows a true rate of 13%.

The model above, with the threshold 0.15 that `--tune` chose on the validation split, on
boards generated afterwards with other seeds (95% intervals in brackets):

| Boards | Defective boards passed | Good boards rejected |
|---|---|---|
| 800 new boards (`--seed 1`) | 2 of 488 (0.4%; 0.1–1.5%) | 4 of 312 (1.3%; 0.5–3.2%) |
| 320 purple boards, a colour it never saw | 0 of 194 (0.0%; 0.0–1.9%) | 1 of 126 (0.8%; 0.1–4.4%) |

| Defect, on the 800 boards | Precision | Recall |
|---|---|---|
| `misaligned_component` | 97.3% | 96.8% |
| `missing_component` | 98.3% | 99.4% |
| `solder_bridge` | 100.0% | 99.4% |
| `wrong_polarity` | 98.9% | 100.0% |

The same 800 boards with the picture changed (`--robustness`):

| Change | Defective boards passed | Good boards rejected |
|---|---|---|
| darker | 0.6% | 1.3% |
| brighter | 0.6% | 1.6% |
| uneven light | 0.6% | 1.0% |
| out of focus | 0.4% | 1.9% |
| sensor noise | 0.4% | 8.3% |
| warm light | 0.6% | 1.9% |
| upside down | 0.4% | 1.3% |
| quarter turn | 0.4% | 2.9% |
| rotated 4 degrees | 0.8% | 13.5% |

The weak spots are noise and rotation: turned 4° beyond what the camera model already does,
about one good board in seven is rejected. Fix the board's position, or widen the rotation
in `synth/camera.py` and train again.

Batch inspect a folder (`.png`, `.jpg`, `.jpeg`, `.bmp`, any case) and print the yield summary.
A missing or empty folder is rejected before the model loads. An image that can't be
read is logged as `ERROR`, fires the reject line and counts against the yield; the rest
of the batch carries on. `--strict` exits with 1 unless every board passed:

```bash
pcb-aoi-inspect --model runs/aoi/weights/best.pt \
                --batch dataset/images/test \
                --audit audit.jsonl --conf 0.15
```

```
{
  "total": 200,
  "pass": 72,
  "fail": 128,
  "error": 0,
  "yield_pct": 36.0,
  "avg_latency_ms": 27.52,
  "defects": {
    "solder_bridge": 49,
    "wrong_polarity": 47,
    "missing_component": 43,
    "misaligned_component": 39
  }
}
```

Dashboard:

```bash
streamlit run src/pcb_aoi/dashboard/app.py -- --model runs/aoi/weights/best.pt
```

Single boards by upload, or a whole folder with a per-board table.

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

The suite needs no weights or GPU: a stand-in detector returns the generator's own
labels, and everything around it runs for real, including the CLI, the Raspberry Pi
backend (stubbed library) and the Streamlit dashboard. To run the README's commands with
a model that is really trained (about five minutes on a CPU, downloads `yolov8n.pt`):

```bash
PCB_REAL_E2E=1 pytest tests/test_real_model.py
```

CI runs both, plus `ruff check .`.

## Caveats

- All boards are drawn, in training and in testing. The results show that the detector
  copes with new layouts, colours and camera settings **of this generator**. They say
  nothing about photos of real boards, which have solder joints, reflections, markings and
  clutter that aren't modelled. For those you would need real labelled images, at least to
  test on.
- The generator models a handful of package types (QFP, chip resistors), not a
  full component library, and four defect classes, not the long tail a real line
  sees.
- There is no camera ingest, calibration, model registry, or drift monitoring —
  this is a self-contained reference pipeline, not a deployed line controller.

## License

MIT
