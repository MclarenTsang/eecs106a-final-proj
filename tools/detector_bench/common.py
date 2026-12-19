"""Shared paths and helpers for the detector comparison.

Needs only numpy and opencv, so it imports in every virtual environment.
Import this module before torch, transformers or ultralytics: it points their
caches at the benchmark data folder.
"""
import importlib
import os
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DETBENCH_DATA", HERE / "data"))
CACHE = DATA / "cache"
WEIGHTS = CACHE / "weights"

for _key, _path in {
    "HF_HOME": CACHE / "hf",
    "TORCH_HOME": CACHE / "torch",
    "YOLO_CONFIG_DIR": CACHE / "ultralytics",
}.items():
    os.environ.setdefault(_key, str(_path))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Objects that appear in the recorded runs. "robot" is the TurtleBot, which is
# not a COCO class, so only open-vocabulary models can be scored on it.
TARGETS = ["apple", "orange", "bottle", "cup", "laptop", "umbrella", "book", "robot"]

# Text given to open-vocabulary models, one phrase per target.
PROMPTS = {
    "apple": "apple",
    "orange": "orange",
    "bottle": "bottle",
    "cup": "cup",
    "laptop": "laptop",
    "umbrella": "umbrella",
    "book": "book",
    "robot": "small wheeled robot",
}

# Model label -> target name, for labels that mean the same object.
ALIASES = {
    "mug": "cup",
    "coffee mug": "cup",
    "water bottle": "bottle",
    "laptop computer": "laptop",
    "small wheeled robot": "robot",
    "turtlebot": "robot",
    # Older COCO label spellings used by some Hugging Face checkpoints; these
    # only matter for the "mislabelled as" report.
    "tvmonitor": "tv",
    "diningtable": "dining table",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
}

FAMILIES = ("detector", "open_vocab", "instance_seg", "box_prompt_seg")


def canonical(label):
    """Lower-case a model label and fold aliases onto the target names."""
    label = str(label).strip().lower()
    return ALIASES.get(label, label)


def load_adapter(name):
    """Import adapters/<name>.py as a module."""
    return importlib.import_module(f"adapters.{name}")


def list_frames(frame_dir):
    """Image files in a folder, sorted by name."""
    frame_dir = Path(frame_dir)
    return sorted(
        p for p in frame_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )


def read_bgr(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def mask_contact(mask):
    """Floor-contact pixel and area of a boolean mask.

    The contact point is the mean column of the lowest three mask rows and the
    lowest mask row. Returns ([x, y], area) or (None, 0) for an empty mask.
    """
    rows, cols = mask.nonzero()
    if rows.size == 0:
        return None, 0
    bottom = int(rows.max())
    near = rows >= bottom - 2
    return [float(cols[near].mean()), float(bottom)], int(rows.size)
