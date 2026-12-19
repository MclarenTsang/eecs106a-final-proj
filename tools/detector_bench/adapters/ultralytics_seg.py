"""Ultralytics YOLO instance segmentation (COCO weights).

Each detection carries the floor-contact pixel of its mask as well as its box.
Masks come back at the input image's resolution (retina_masks=True), box-local,
so no full-frame mask is built per detection.
"""
import common

VENV = "shared"
FAMILY = "instance_seg"

VARIANTS = {
    "yolov8n-seg": {
        "weights": "yolov8n-seg.pt",
        "params_m": 3.40,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-seg.pt",
        "license": "AGPL-3.0",
        "note": "6.7 MiB; fused parameter count (3.41 M before fusing).",
    },
    "yolov8s-seg": {
        "weights": "yolov8s-seg.pt",
        "params_m": 11.81,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-seg.pt",
        "license": "AGPL-3.0",
        "note": "22.8 MiB; fused parameter count (11.82 M before fusing).",
    },
    "yolo11n-seg": {
        "weights": "yolo11n-seg.pt",
        "params_m": 2.87,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt",
        "license": "AGPL-3.0",
        "note": "5.9 MiB; fused parameter count (2.88 M before fusing).",
    },
    "yolo11s-seg": {
        "weights": "yolo11s-seg.pt",
        "params_m": 10.10,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s-seg.pt",
        "license": "AGPL-3.0",
        "note": "19.7 MiB; fused parameter count (10.11 M before fusing).",
    },
    "yolo26n-seg": {
        "weights": "yolo26n-seg.pt",
        "params_m": 2.72,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt",
        "license": "AGPL-3.0",
        "note": "6.4 MiB; NMS-free; fused parameter count (3.13 M with the training-only one-to-many head).",
    },
    "yolo26s-seg": {
        "weights": "yolo26s-seg.pt",
        "params_m": 10.40,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.pt",
        "license": "AGPL-3.0",
        "note": "22.4 MiB; NMS-free; fused parameter count (11.51 M with the training-only one-to-many head).",
    },
}


def load(variant, device):
    import numpy as np
    import torch
    from ultralytics import YOLO

    model = YOLO(str(common.WEIGHTS / VARIANTS[variant]["weights"]))  # downloads on first use
    # The first call builds the predictor, which resets torch's CPU thread count.
    model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=640, device=device, verbose=False)
    if device == "cpu":
        torch.set_num_threads(4)
    return {"yolo": model, "device": device}


def predict(model, image_bgr, prompts=None, boxes=None):
    result = model["yolo"].predict(
        image_bgr, imgsz=640, conf=0.05, retina_masks=True, device=model["device"], verbose=False
    )[0]
    if result.masks is None:
        return []
    # With retina_masks the masks are already in image pixels and crops() passes
    # them through; otherwise it rescales them to the image, undoing the letterbox.
    crops = result.masks.crops(image_bgr.shape[:2])
    dets = []
    for xyxy, score, cls, ((mx, my, _, _), mask) in zip(
        result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), crops
    ):
        contact, area = common.mask_contact(mask.cpu().numpy() > 0)
        if contact is not None:
            contact = [contact[0] + mx, contact[1] + my]
        dets.append({
            "label": result.names[int(cls)].lower(),
            "score": float(score),
            "box": [float(v) for v in xyxy],
            "contact": contact,
            "mask_area": area,
        })
    return dets
