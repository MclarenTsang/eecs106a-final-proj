"""Ultralytics YOLO detectors (COCO weights): the live YOLOv8n baseline and its relatives.

predict() calls the model the way the live detector does
(src/eye_perception/eye_perception/yolo_obstacles.py: BGR array in, iou 0.45,
library defaults for everything else), except that the score cut is 0.05
instead of the live 0.45. Every variant is called the same way, so YOLO26 runs
with this ultralytics version's default head (one-to-many plus NMS).
"""
import common

CONF = 0.05
IOU = 0.45  # YoloDetector's default; perception_node does not override it

FAMILY = "detector"
VENV = "shared"
VARIANTS = {
    "yolov8n": {
        "weights": "yolov8n.pt",
        "params_m": 3.16,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt",
        "license": "AGPL-3.0",
        "note": "baseline: the live model and predict call; 6.5 MB",
    },
    "yolov8n_960": {
        "weights": "yolov8n.pt",
        "params_m": 3.16,
        "imgsz": 960,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt",
        "license": "AGPL-3.0",
        "note": "baseline weights at imgsz 960; 6.5 MB",
    },
    "yolov8s": {
        "weights": "yolov8s.pt",
        "params_m": 11.17,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s.pt",
        "license": "AGPL-3.0",
        "note": "22.6 MB",
    },
    "yolov8m": {
        "weights": "yolov8m.pt",
        "params_m": 25.90,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m.pt",
        "license": "AGPL-3.0",
        "note": "52.1 MB",
    },
    "yolo11n": {
        "weights": "yolo11n.pt",
        "params_m": 2.62,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt",
        "license": "AGPL-3.0",
        "note": "5.6 MB",
    },
    "yolo11s": {
        "weights": "yolo11s.pt",
        "params_m": 9.46,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt",
        "license": "AGPL-3.0",
        "note": "19.3 MB",
    },
    "yolo26n": {
        "weights": "yolo26n.pt",
        "params_m": 2.57,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
        "license": "AGPL-3.0",
        "note": "params count both heads (2.41 M fused); default one-to-many head + NMS; 5.5 MB",
    },
    "yolo26s": {
        "weights": "yolo26s.pt",
        "params_m": 10.01,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
        "license": "AGPL-3.0",
        "note": "params count both heads (9.50 M fused); default one-to-many head + NMS; 20.4 MB",
    },
}


def load(variant, device):
    import torch
    from ultralytics import YOLO

    if device == "cpu":
        torch.set_num_threads(4)
    info = VARIANTS[variant]
    # A missing official weight downloads by file name into this path.
    model = YOLO(str(common.WEIGHTS / info["weights"]))
    return {"model": model, "imgsz": info["imgsz"], "device": device}


def predict(model, image_bgr, prompts=None, boxes=None):
    result = model["model"].predict(
        source=image_bgr, conf=CONF, iou=IOU, imgsz=model["imgsz"],
        device=model["device"], verbose=False,
    )[0]
    names = result.names
    xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    return [
        {"label": str(names[int(c)]).lower(), "score": float(s), "box": [float(v) for v in b]}
        for b, s, c in zip(xyxy, scores, classes)
    ]
