"""RF-DETR detectors (Roboflow's `rfdetr` package, COCO weights).

A DETR-style detector on a DINOv2 backbone. The package downloads each
checkpoint from Roboflow's own host into DATA/cache/weights/rfdetr (set through
RF_HOME). Runs the package's plain PyTorch path in fp32 (no
optimize_for_inference). Labels come from the package's COCO table, which uses
the 91-id COCO category scheme.
"""
import logging
import os

import common
import cv2

FAMILY = "detector"
VENV = "rfdetr"
VARIANTS = {
    "nano": {
        "weights": "rf-detr-nano.pth",
        "params_m": 30.5,
        "imgsz": 384,
        "source": "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
        "license": "Apache-2.0",
        "note": "rfdetr.RFDETRNano",
    },
    "small": {
        "weights": "rf-detr-small.pth",
        "params_m": 32.1,
        "imgsz": 512,
        "source": "https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth",
        "license": "Apache-2.0",
        "note": "rfdetr.RFDETRSmall",
    },
    "medium": {
        "weights": "rf-detr-medium.pth",
        "params_m": 33.7,
        "imgsz": 576,
        "source": "https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth",
        "license": "Apache-2.0",
        "note": "rfdetr.RFDETRMedium",
    },
    "base": {
        "weights": "rf-detr-base.pth",
        "params_m": 32.2,
        "imgsz": 560,
        "source": "https://repo.roboflow.com/rfdetr/rf-detr-base-coco.pth",
        "license": "Apache-2.0",
        "note": "rfdetr.RFDETRBase, the original 2025 release, deprecated in rfdetr 1.7; the README "
                "licence table no longer names Base but says plain `pip install rfdetr` ships only "
                "Apache-2.0 models",
    },
}

_CLASSES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "base": "RFDETRBase"}


def load(variant, device):
    os.environ["RF_HOME"] = str(common.WEIGHTS / "rfdetr")
    import torch
    import rfdetr

    if device == "cpu":
        torch.set_num_threads(4)
    model = getattr(rfdetr, _CLASSES[variant])(device=device)
    # predict() would otherwise log a one-time "not optimized" warning.
    logging.getLogger("rf-detr").setLevel(logging.ERROR)
    return model


def predict(model, image_bgr, prompts=None, boxes=None):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    # The package keeps scores strictly above the threshold, so filter here.
    result = model.predict(rgb, threshold=0.0, include_source_image=False)
    dets = []
    for box, score, name in zip(result.xyxy.tolist(), result.confidence.tolist(), result.data["class_name"]):
        if score >= 0.05:
            dets.append({"label": str(name).lower(), "score": float(score), "box": [float(v) for v in box]})
    return dets
