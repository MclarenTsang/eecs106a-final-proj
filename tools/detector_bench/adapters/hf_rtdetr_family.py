"""Real-time DETRs from Hugging Face transformers, COCO weights.

D-FINE (nano, small, medium) and RT-DETRv2 (ResNet-18 and ResNet-50), plus
RT-DETR v1 ResNet-18 as the baseline v2 improves on. All load with
AutoImageProcessor + AutoModelForObjectDetection and are post-processed by the
processor's post_process_object_detection. The processor stretches the frame
to 640x640, as in training. Boxes are clipped to the image, as YOLO's are.
"""
import common  # noqa: F401  (points HF_HOME at the data folder)
import cv2

FAMILY = "detector"
VENV = "shared"
VARIANTS = {
    "dfine_n": {
        "weights": "ustc-community/dfine-nano-coco",
        "params_m": 3.77,
        "imgsz": 640,
        "source": "https://huggingface.co/ustc-community/dfine-nano-coco",
        "license": "Apache-2.0",
        "note": "D-FINE-N, trained on COCO only",
    },
    "dfine_s": {
        "weights": "ustc-community/dfine-small-coco",
        "params_m": 10.31,
        "imgsz": 640,
        "source": "https://huggingface.co/ustc-community/dfine-small-coco",
        "license": "Apache-2.0",
        "note": "D-FINE-S, trained on COCO only (not the Objects365-pretrained obj2coco checkpoint)",
    },
    "dfine_m": {
        "weights": "ustc-community/dfine-medium-coco",
        "params_m": 19.56,
        "imgsz": 640,
        "source": "https://huggingface.co/ustc-community/dfine-medium-coco",
        "license": "Apache-2.0",
        "note": "D-FINE-M, trained on COCO only (not the Objects365-pretrained obj2coco checkpoint)",
    },
    "rtdetrv2_r18": {
        "weights": "PekingU/rtdetr_v2_r18vd",
        "params_m": 20.17,
        "imgsz": 640,
        "source": "https://huggingface.co/PekingU/rtdetr_v2_r18vd",
        "license": "Apache-2.0",
        "note": "RT-DETRv2-S, ResNet-18-vd backbone, COCO",
    },
    "rtdetrv2_r50": {
        "weights": "PekingU/rtdetr_v2_r50vd",
        "params_m": 42.89,
        "imgsz": 640,
        "source": "https://huggingface.co/PekingU/rtdetr_v2_r50vd",
        "license": "Apache-2.0",
        "note": "RT-DETRv2-L, ResNet-50-vd backbone, COCO",
    },
    "rtdetr_r18": {
        "weights": "PekingU/rtdetr_r18vd",
        "params_m": 20.17,
        "imgsz": 640,
        "source": "https://huggingface.co/PekingU/rtdetr_r18vd",
        "license": "Apache-2.0",
        "note": "RT-DETR (v1), ResNet-18-vd backbone, COCO",
    },
}

SCORE_MIN = 0.05


def load(variant, device):
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    if device == "cpu":
        torch.set_num_threads(4)
    hub_id = VARIANTS[variant]["weights"]
    processor = AutoImageProcessor.from_pretrained(hub_id)
    net = AutoModelForObjectDetection.from_pretrained(hub_id).to(device).eval()
    names = {int(i): name.lower() for i, name in net.config.id2label.items()}
    return {"processor": processor, "net": net, "names": names, "device": device}


def predict(model, image_bgr, prompts=None, boxes=None):
    import torch

    height, width = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    inputs = model["processor"](images=rgb, return_tensors="pt").to(model["device"])
    with torch.inference_mode():
        outputs = model["net"](**inputs)
    result = model["processor"].post_process_object_detection(
        outputs, threshold=SCORE_MIN, target_sizes=[(height, width)]
    )[0]
    dets = []
    for box, score, label in zip(
        result["boxes"].tolist(), result["scores"].tolist(), result["labels"].tolist()
    ):
        x1, y1, x2, y2 = box
        dets.append({
            "label": model["names"][label],
            "score": float(score),
            "box": [
                float(min(max(x1, 0.0), width)),
                float(min(max(y1, 0.0), height)),
                float(min(max(x2, 0.0), width)),
                float(min(max(y2, 0.0), height)),
            ],
        })
    return dets
