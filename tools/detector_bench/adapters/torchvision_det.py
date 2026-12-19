"""Classic torchvision detectors with their default COCO weights.

Faster R-CNN (two-stage) and SSDlite, RetinaNet and FCOS (one-stage) from
torchvision 0.26, as a pre-YOLOv8 reference point. Each model's own score
threshold is set to 0.05 so that low-score boxes come back for scoring.
"""
import common  # noqa: F401  (points TORCH_HOME at the data folder)

FAMILY = "detector"
VENV = "shared"
VARIANTS = {
    "fasterrcnn_mobilenet_v3_large_fpn": {
        "weights": "FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1",
        "params_m": 19.39,
        "imgsz": 800,
        "source": "https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
        "license": "BSD-3-Clause (torchvision code); weights have no licence of their own, torchvision says they may carry the training data's terms (COCO, ImageNet-1k backbone)",
        "note": "short side resized to 800, long side at most 1333; score threshold 0.05, no per-image box cap",
    },
    "fasterrcnn_resnet50_fpn_v2": {
        "weights": "FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1",
        "params_m": 43.71,
        "imgsz": 800,
        "source": "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
        "license": "BSD-3-Clause (torchvision code); weights have no licence of their own, torchvision says they may carry the training data's terms (COCO, ImageNet-1k backbone)",
        "note": "short side resized to 800, long side at most 1333; score threshold 0.05, no per-image box cap",
    },
    "ssdlite320_mobilenet_v3_large": {
        "weights": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1",
        "params_m": 3.44,
        "imgsz": 320,
        "source": "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        "license": "BSD-3-Clause (torchvision code); weights have no licence of their own, torchvision says they may carry the training data's terms (COCO, ImageNet-1k backbone)",
        "note": "image stretched to 320x320; score threshold 0.05, no per-image box cap",
    },
    "retinanet_resnet50_fpn_v2": {
        "weights": "RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1",
        "params_m": 38.2,
        "imgsz": 800,
        "source": "https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth",
        "license": "BSD-3-Clause (torchvision code); weights have no licence of their own, torchvision says they may carry the training data's terms (COCO, ImageNet-1k backbone)",
        "note": "short side resized to 800, long side at most 1333; score threshold 0.05, no per-image box cap",
    },
    "fcos_resnet50_fpn": {
        "weights": "FCOS_ResNet50_FPN_Weights.COCO_V1",
        "params_m": 32.27,
        "imgsz": 800,
        "source": "https://download.pytorch.org/models/fcos_resnet50_fpn_coco-99b0c9b7.pth",
        "license": "BSD-3-Clause (torchvision code); weights have no licence of their own, torchvision says they may carry the training data's terms (COCO, ImageNet-1k backbone)",
        "note": "short side resized to 800, long side at most 1333; score threshold 0.05, no per-image box cap",
    },
}

SCORE_MIN = 0.05
# The default per-image caps (100 for Faster R-CNN and FCOS) would cut boxes
# above 0.05: FCOS alone returns 750-960 per smoke frame. Set it out of reach.
MAX_DETS = 10000


def load(variant, device):
    import torch
    from torchvision.models import get_model, get_weight

    if device == "cpu":
        torch.set_num_threads(4)
    weights = get_weight(VARIANTS[variant]["weights"])
    net = get_model(variant, weights=weights)
    heads = net.roi_heads if hasattr(net, "roi_heads") else net  # Faster R-CNN keeps them in roi_heads
    heads.score_thresh = SCORE_MIN
    heads.detections_per_img = MAX_DETS
    net.eval().to(device)
    # The 91 COCO ids include a background slot and unused "N/A" ids.
    names = {
        i: name.lower()
        for i, name in enumerate(weights.meta["categories"])
        if name not in ("__background__", "N/A")
    }
    return {"net": net, "names": names, "device": device}


def predict(model, image_bgr, prompts=None, boxes=None):
    import torch

    rgb = torch.from_numpy(image_bgr[:, :, ::-1].copy()).to(model["device"])
    x = rgb.permute(2, 0, 1).float().div_(255.0)
    with torch.inference_mode():
        out = model["net"]([x])[0]
    dets = []
    for box, score, label in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist()):
        name = model["names"].get(label)
        if name is not None and score >= SCORE_MIN:
            dets.append({"label": name, "score": float(score), "box": [float(v) for v in box]})
    return dets
