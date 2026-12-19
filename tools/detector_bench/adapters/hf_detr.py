"""Early transformer detectors from Hugging Face transformers, COCO weights.

DETR and Conditional DETR (ResNet-50 backbone) and YOLOS (plain ViT), as a
pre-YOLOv8 reference point. Boxes come from the image processor's own
post_process_object_detection at a 0.05 score threshold.
"""
import common  # noqa: F401  (points HF_HOME at the data folder)

FAMILY = "detector"
VENV = "shared"
VARIANTS = {
    "detr-resnet-50": {
        "weights": "facebook/detr-resnet-50",
        "params_m": 41.52,
        "imgsz": 800,
        "source": "https://huggingface.co/facebook/detr-resnet-50",
        "license": "Apache-2.0",
        "note": "short side resized to 800, long side at most 1333; timm ResNet-50 backbone",
    },
    "conditional-detr-resnet-50": {
        "weights": "microsoft/conditional-detr-resnet-50",
        "params_m": 43.42,
        "imgsz": 800,
        "source": "https://huggingface.co/microsoft/conditional-detr-resnet-50",
        "license": "Apache-2.0",
        "note": "short side resized to 800, long side at most 1333; timm ResNet-50 backbone; all (query, class) pairs >= 0.05 kept",
    },
    "yolos-tiny": {
        "weights": "hustvl/yolos-tiny",
        "params_m": 6.49,
        "imgsz": 512,
        "source": "https://huggingface.co/hustvl/yolos-tiny",
        "license": "Apache-2.0",
        "note": "short side resized to 512, long side at most 1333",
    },
    "yolos-small": {
        "weights": "hustvl/yolos-small",
        "params_m": 30.68,
        "imgsz": 800,
        "source": "https://huggingface.co/hustvl/yolos-small",
        "license": "Apache-2.0",
        "note": "short side resized to 800, long side at most 1333",
    },
}

SCORE_MIN = 0.05


def load(variant, device):
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    if device == "cpu":
        torch.set_num_threads(4)
    repo = VARIANTS[variant]["weights"]
    processor = AutoImageProcessor.from_pretrained(repo)
    net = AutoModelForObjectDetection.from_pretrained(repo).eval().to(device)
    # Conditional DETR scores every (query, class) pair and keeps the top 100 by
    # default, which drops boxes above 0.05 (up to 383 per smoke frame). Keep all.
    post = {}
    if variant.startswith("conditional"):
        post["top_k"] = net.config.num_queries * net.config.num_labels
    return {"net": net, "processor": processor, "post": post, "device": device}


def predict(model, image_bgr, prompts=None, boxes=None):
    import torch

    rgb = image_bgr[:, :, ::-1].copy()
    height, width = rgb.shape[:2]
    inputs = model["processor"](images=rgb, return_tensors="pt").to(model["device"])
    with torch.inference_mode():
        outputs = model["net"](**inputs)
    result = model["processor"].post_process_object_detection(
        outputs, threshold=SCORE_MIN, target_sizes=[(height, width)], **model["post"]
    )[0]
    names = model["net"].config.id2label
    dets = []
    for (x1, y1, x2, y2), score, label in zip(
        result["boxes"].tolist(), result["scores"].tolist(), result["labels"].tolist()
    ):
        name = names[label]
        if name == "N/A":  # placeholder for unused COCO ids, not a class
            continue
        # Box centres are inside the image but the edges can run past it: clip.
        box = [max(x1, 0.0), max(y1, 0.0), min(x2, float(width)), min(y2, float(height))]
        dets.append({"label": name.lower(), "score": float(score), "box": box})
    return dets
