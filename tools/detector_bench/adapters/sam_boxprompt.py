"""Segment Anything family as a second stage: detector box -> mask -> floor contact.

Each input box prompts the model for one mask, and common.mask_contact() turns
the mask into a floor-contact pixel. SAM, MobileSAM and SAM 2.1 run through
ultralytics' SAM class with all boxes of a frame in one call. FastSAM is a
YOLOv8-seg model: it segments everything in one pass, then for each box
ultralytics' FastSAM prompt picks the mask with the highest IoU with the box.
"""
import common

FAMILY = "box_prompt_seg"
VENV = "shared"
VARIANTS = {
    "mobile_sam": {
        "weights": "mobile_sam.pt",
        "params_m": 10.13,
        "imgsz": 1024,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt",
        "license": "Apache-2.0",
        "note": "MobileSAM (TinyViT encoder + SAM decoder), github.com/ChaoningZhang/MobileSAM",
    },
    "sam2.1_t": {
        "weights": "sam2.1_t.pt",
        "params_m": 38.96,
        "imgsz": 1024,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt",
        "license": "Apache-2.0",
        "note": "SAM 2.1 Hiera-T, github.com/facebookresearch/sam2; 31.44 M used on single images "
                "(the rest is video memory)",
    },
    "sam2.1_s": {
        "weights": "sam2.1_s.pt",
        "params_m": 46.06,
        "imgsz": 1024,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_s.pt",
        "license": "Apache-2.0",
        "note": "SAM 2.1 Hiera-S, github.com/facebookresearch/sam2; 38.54 M used on single images "
                "(the rest is video memory)",
    },
    "sam2.1_b": {
        "weights": "sam2.1_b.pt",
        "params_m": 80.85,
        "imgsz": 1024,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_b.pt",
        "license": "Apache-2.0",
        "note": "SAM 2.1 Hiera-B+, github.com/facebookresearch/sam2; 73.33 M used on single images "
                "(the rest is video memory)",
    },
    "sam_b": {
        "weights": "sam_b.pt",
        "params_m": 93.74,
        "imgsz": 1024,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/sam_b.pt",
        "license": "Apache-2.0",
        "note": "original SAM ViT-B, github.com/facebookresearch/segment-anything; reference",
    },
    "fastsam-s": {
        "weights": "FastSAM-s.pt",
        "params_m": 11.79,
        "imgsz": 1024,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-s.pt",
        "license": "AGPL-3.0",
        "note": "YOLOv8s-seg trained class-agnostic on SA-1B, github.com/CASIA-LMC-Lab/FastSAM; "
                "segments everything (conf 0.4, iou 0.9), then per box keeps the mask with the "
                "highest IoU with the box",
    },
}


def load(variant, device):
    """Return a ready model. device is "cpu" or "cuda"."""
    import numpy as np
    import torch
    from ultralytics import SAM, FastSAM

    common.WEIGHTS.mkdir(parents=True, exist_ok=True)
    path = str(common.WEIGHTS / VARIANTS[variant]["weights"])
    fast = variant.startswith("fastsam")
    model = {"model": FastSAM(path) if fast else SAM(path), "fast": fast, "device": device}
    # ultralytics builds its predictor on the first call and then resets the CPU
    # thread count, so make that call here and set the threads after it.
    predict(model, np.zeros((64, 64, 3), np.uint8), boxes=[{"label": "warmup", "box": [8, 8, 56, 56]}])
    if device == "cpu":
        torch.set_num_threads(4)
    return model


def predict(model, image_bgr, prompts=None, boxes=None):
    """One detection per input box, with the mask's contact point and area."""
    boxes = boxes or []
    if not boxes:
        return []
    xyxy = [[float(v) for v in b["box"]] for b in boxes]
    masks = _fastsam_masks(model, image_bgr, xyxy) if model["fast"] else _sam_masks(model, image_bgr, xyxy)
    dets = []
    for box, given, mask in zip(xyxy, boxes, masks):
        contact, area = common.mask_contact(mask) if mask is not None else (None, 0)
        dets.append({"label": given["label"], "score": 1.0, "box": box, "contact": contact, "mask_area": area})
    return dets


def _sam_masks(model, image_bgr, xyxy):
    """Masks at image size, in box order (None where the model returned none)."""
    result = model["model"].predict(image_bgr, bboxes=xyxy, conf=0.0, device=model["device"], verbose=False)[0]
    masks = [None] * len(xyxy)
    if result.masks is not None:
        # The class column holds the index of the prompt box each mask came from.
        for i, mask in zip(result.boxes.cls.int().tolist(), result.masks.data.cpu().numpy()):
            masks[i] = mask
    return masks


def _fastsam_masks(model, image_bgr, xyxy):
    """Masks at image size, in box order (None where no mask overlaps the box)."""
    fastsam = model["model"]
    everything = fastsam.predict(image_bgr, conf=0.4, iou=0.9, imgsz=1024, retina_masks=True,
                                 device=model["device"], verbose=False)
    masks = []
    for box in xyxy:
        # One box per call: with several boxes ultralytics returns the chosen masks in its own order.
        result = fastsam.predictor.prompt(everything, bboxes=[box])[0]
        masks.append(result.masks.data[0].cpu().numpy() if result.masks is not None and len(result) else None)
    return masks
