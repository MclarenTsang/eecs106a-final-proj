# Detector comparison

Offline comparison of object detectors and segmenters on frames recorded
during the real runs. The live system uses YOLOv8n (COCO weights) and turns
the bottom-centre of each box into a floor position. This folder asks whether
another model would have done that job better, and at what cost in time.

Nothing here touches the robots. Everything runs on recorded frames.

## Layout

    common.py        paths, target classes, prompts, mask_contact()
    smoke.py         run one adapter variant on a few frames and check its output
    adapters/*.py    one file per model family (contract below)
    run_bench.py     timed run of one adapter variant on one frame set
    run_all.py       runs every adapter variant, one process each
    metrics.py       scores predictions against the labels
    report.py        tables and charts
    labels/          ground-truth boxes

Large files stay out of the repo. Set `DETBENCH_DATA` to a folder holding:

    frames/<set>/*.png   frame sets
    frames_smoke/        three frames for quick checks
    cache/               model weights (hf/, torch/, weights/, ultralytics/)
    venvs/<name>/        extra virtual environments
    results/             prediction and metric files
    smoke_out/           overlay images from smoke.py

## Adapter contract

Each `adapters/<name>.py` defines:

    FAMILY = "detector"   # or "open_vocab", "instance_seg", "box_prompt_seg"
    VENV = "shared"       # or the folder name under DATA/venvs/ this adapter needs
    VARIANTS = {
        "yolov8n": {
            "weights": "yolov8n.pt",       # file or hub id
            "params_m": 3.2,               # parameters, millions
            "imgsz": 640,                  # network input size, or None
            "source": "https://...",       # where the weights come from
            "license": "AGPL-3.0",
            "note": "",
        },
    }

    def load(variant, device):
        """Return a ready model. device is "cpu" or "cuda"."""

    def predict(model, image_bgr, prompts=None, boxes=None):
        """Return a list of detections for one image (numpy HxWx3, BGR, uint8)."""

A detection is a dict:

    {"label": "cup", "score": 0.91, "box": [x1, y1, x2, y2]}

and for models that produce masks, two more keys from `common.mask_contact()`:

    "contact": [x, y]     # floor-contact pixel taken from the mask
    "mask_area": 1234     # mask pixels

Rules:

- `label` is the model's own class name in lower case. Do not map or filter
  classes inside the adapter; `common.canonical()` does that when scoring.
- `box` is in pixels of the image that was passed in, as plain Python floats.
- Return every detection with score >= 0.05. Scoring picks thresholds later.
- `predict()` covers the whole path from the BGR image to the list, so the
  timed number includes pre- and post-processing. It must not print.
- `open_vocab`: `prompts` is a list of phrases (`common.PROMPTS.values()`).
  The label of each detection is the phrase it matched.
- `box_prompt_seg` (SAM family): `boxes` is a list of `{"label", "box"}`.
  Return one detection per input box with the same label and box, score 1.0,
  plus `contact` and `mask_area`.
- Import `common` before torch, transformers or ultralytics. Download weights
  into `common.WEIGHTS` or the Hugging Face cache, never into the repo.
- Keep heavy imports inside `load()` so that reading `VARIANTS` is cheap.
- `VENV` and `VARIANTS` must be plain literals: the driver reads them
  with `ast` and does not import the module to find them.

## Prediction file

`run_bench.py` writes `DATA/results/<set>/<adapter>__<variant>__<device>.json`:

    {
      "adapter": "ultralytics_yolo", "variant": "yolov8n", "family": "detector",
      "device": "cpu", "info": { ...the VARIANTS entry... },
      "load_s": 1.2, "warmup": 5,
      "timing_ms": {"median": 31.0, "p90": 36.2, "mean": 32.1},
      "frames": {"<frame file name>": {"ms": 30.8, "dets": [ ... ]}}
    }

## Labels

`labels/<set>.json`:

    {"frames": {"<frame file name>": {"size": [w, h], "objects": [
        {"label": "cup", "box": [x1, y1, x2, y2], "hard": false}
    ]}}}

`label` is one of `common.TARGETS`. `hard` marks an object that is mostly
hidden or cut by the image edge; hard objects are neither required nor
penalised.
