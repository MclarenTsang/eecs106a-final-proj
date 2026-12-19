"""Ultralytics open-vocabulary detectors: YOLO-World v2 and YOLOE, text prompts.

The live system can only name the 80 COCO classes. These models take phrases
instead ("small wheeled robot"), so the operator could ask for any object.
predict() sets the phrases as the model's classes and labels each detection
with the phrase it matched.

Setting the classes runs a text encoder (CLIP ViT-B/32 for YOLO-World,
MobileCLIP-B(LT) for YOLOE). That is done once and kept while the prompt list
is unchanged, so the per-frame time is detection only; the one-off encoding
time goes into LAST_SETUP_S[variant]. The encoder weights are fetched into
common.WEIGHTS here: left alone, ultralytics would put them under its relative
weights_dir, i.e. the current folder.

The predict call matches ultralytics_yolo.py (conf 0.05, iou 0.45, imgsz 640),
with each model's library defaults otherwise (YOLOE uses class-agnostic NMS).
YOLOE also returns masks; as in ultralytics_seg.py they come back at the input
image's size (retina_masks=True) and give "contact" and "mask_area".

Needs the clip package ultralytics asks for
(git+https://github.com/ultralytics/CLIP.git), so it runs in its own venv.
"""
import os
import time

import common

# Without the clip package ultralytics would pip-install it into whatever
# environment is running; fail instead.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

CONF = 0.05
IOU = 0.45  # as ultralytics_yolo.py, the live detector's value

FAMILY = "open_vocab"
VENV = "ultraov"
VARIANTS = {
    "yolov8s-worldv2": {
        "weights": "yolov8s-worldv2.pt",
        "params_m": 12.76,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt",
        "license": "AGPL-3.0",
        "text_encoder": "CLIP ViT-B/32, https://openaipublic.azureedge.net/clip/models/"
                        "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
        "note": "25.9 MB; params exclude the text encoder",
    },
    "yolov8m-worldv2": {
        "weights": "yolov8m-worldv2.pt",
        "params_m": 28.38,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-worldv2.pt",
        "license": "AGPL-3.0",
        "text_encoder": "CLIP ViT-B/32, https://openaipublic.azureedge.net/clip/models/"
                        "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
        "note": "57.2 MB; params exclude the text encoder",
    },
    "yoloe-11s-seg": {
        "weights": "yoloe-11s-seg.pt",
        "params_m": 13.71,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11s-seg.pt",
        "license": "AGPL-3.0",
        "text_encoder": "MobileCLIP-B(LT), https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip_blt.ts",
        "note": "27.8 MB; params exclude the text encoder",
    },
    "yoloe-11m-seg": {
        "weights": "yoloe-11m-seg.pt",
        "params_m": 29.89,
        "imgsz": 640,
        "source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11m-seg.pt",
        "license": "AGPL-3.0",
        "text_encoder": "MobileCLIP-B(LT), https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip_blt.ts",
        "note": "60.3 MB; params exclude the text encoder",
    },
}

LAST_SETUP_S = {}  # variant -> seconds to encode the current prompt list


def load(variant, device):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.text_model import CLIP, MobileCLIPTS

    yolo = YOLO(str(common.WEIGHTS / VARIANTS[variant]["weights"]))  # downloads on first use
    yolo.to(device)
    world = "world" in variant
    if world:
        from clip import clip

        path = clip._download(clip._MODELS["ViT-B/32"], str(common.WEIGHTS / "clip"))  # checks the SHA-256
        encoder = CLIP(path, device)
    else:
        encoder = MobileCLIPTS(device, weight=str(common.WEIGHTS / "mobileclip_blt.ts"))
    yolo.model.clip_model = encoder  # what get_text_pe(cache_clip_model=True) uses
    if device == "cpu":
        torch.set_num_threads(4)
    return {"yolo": yolo, "world": world, "variant": variant, "device": device, "prompts": None}


def set_prompts(model, prompts):
    """Encode the phrases and make them the model's classes."""
    import numpy as np
    import torch

    yolo, inner = model["yolo"], model["yolo"].model
    start = time.perf_counter()
    if model["world"]:
        # YOLOWorld.set_classes(), but with the encoder loaded in load()
        inner.set_classes(prompts, cache_clip_model=True)
        inner.names = list(prompts)
        yolo.predictor = None
    else:
        yolo.set_classes(prompts, inner.get_text_pe(prompts, cache_clip_model=True))
    if model["device"] == "cuda":
        torch.cuda.synchronize()
    LAST_SETUP_S[model["variant"]] = time.perf_counter() - start
    model["prompts"] = list(prompts)
    # Build the new predictor now rather than on the next frame. Building it
    # resets torch's CPU thread count, so put back the caller's count.
    threads = torch.get_num_threads()
    yolo.predict(np.zeros((64, 64, 3), np.uint8), imgsz=640, device=model["device"], verbose=False)
    torch.set_num_threads(threads)


def predict(model, image_bgr, prompts=None, boxes=None):
    if list(prompts) != model["prompts"]:
        set_prompts(model, list(prompts))
    result = model["yolo"].predict(
        image_bgr, conf=CONF, iou=IOU, imgsz=640, retina_masks=True,
        device=model["device"], verbose=False,
    )[0]
    dets = [
        {"label": result.names[int(c)].lower(), "score": float(s), "box": [float(v) for v in b]}
        for b, s, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())
    ]
    if result.masks is not None:
        # With retina_masks the masks are already in image pixels, box-local.
        for det, ((mx, my, _, _), mask) in zip(dets, result.masks.crops(image_bgr.shape[:2])):
            contact, area = common.mask_contact(mask.cpu().numpy() > 0)
            det["contact"] = None if contact is None else [contact[0] + mx, contact[1] + my]
            det["mask_area"] = area
    return dets
