"""Ultralytics RT-DETR detectors (COCO weights), transformer-based and NMS-free.

predict() uses the same call as the YOLO adapter (BGR array in, imgsz 640,
score cut 0.05). RT-DETR has no NMS step, so there is no iou argument.
"""
import common

CONF = 0.05

FAMILY = "detector"
VENV = "shared"
VARIANTS = {
    "rtdetr-l": {
        "weights": "rtdetr-l.pt",
        "params_m": 32.97,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt",
        "license": "AGPL-3.0",
        "note": "66.5 MB",
    },
    "rtdetr-x": {
        "weights": "rtdetr-x.pt",
        "params_m": 67.47,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-x.pt",
        "license": "AGPL-3.0",
        "note": "135.8 MB",
    },
}


def load(variant, device):
    import torch
    from ultralytics import RTDETR

    if device == "cpu":
        torch.set_num_threads(4)
    info = VARIANTS[variant]
    # A missing official weight downloads by file name into this path.
    model = RTDETR(str(common.WEIGHTS / info["weights"]))
    return {"model": model, "imgsz": info["imgsz"], "device": device}


def predict(model, image_bgr, prompts=None, boxes=None):
    result = model["model"].predict(
        source=image_bgr, conf=CONF, imgsz=model["imgsz"], device=model["device"], verbose=False,
    )[0]
    names = result.names
    xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    return [
        {"label": str(names[int(c)]).lower(), "score": float(s), "box": [float(v) for v in b]}
        for b, s, c in zip(xyxy, scores, classes)
    ]
