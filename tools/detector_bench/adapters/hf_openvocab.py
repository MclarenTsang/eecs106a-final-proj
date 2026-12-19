"""Open-vocabulary detectors from Hugging Face transformers.

Grounding DINO (tiny, base), LLMDet (tiny, a Grounding DINO model in the
transformers MM-Grounding-DINO classes), OWL-ViT, OWLv2 and OmDet-Turbo. Each
model gets the target phrases as text, and each detection is labelled with the
input phrase it matched, so the model can be asked for objects that are not
COCO classes ("small wheeled robot").

Grounding DINO and LLMDet score text tokens, not phrases, so each of their
boxes is labelled here with its best phrase: a phrase's score is the highest
token probability (sigmoid of the logit) inside that phrase's token span, the
box takes the phrase with the highest score, and that phrase score is the
detection score. One detection per box, kept if the score is at least 0.05.
The processor's post_process_grounded_object_detection is not used for them.
"""
import common  # noqa: F401  (points the Hugging Face cache at the data folder)
import cv2

FAMILY = "open_vocab"
VENV = "shared"
VARIANTS = {
    "grounding-dino-tiny": {
        "weights": "IDEA-Research/grounding-dino-tiny",
        "params_m": 172.3,
        "imgsz": 800,
        "source": "https://huggingface.co/IDEA-Research/grounding-dino-tiny",
        "license": "Apache-2.0",
        "note": "shortest side 800, longest at most 1333 (1333x750 for 16:9); score = best phrase's max token probability, >= 0.05",
    },
    "grounding-dino-base": {
        "weights": "IDEA-Research/grounding-dino-base",
        "params_m": 232.3,
        "imgsz": 800,
        "source": "https://huggingface.co/IDEA-Research/grounding-dino-base",
        "license": "Apache-2.0",
        "note": "shortest side 800, longest at most 1333 (1333x750 for 16:9); score = best phrase's max token probability, >= 0.05",
    },
    "llmdet-tiny": {
        "weights": "iSEE-Laboratory/llmdet_tiny",
        "params_m": 172.9,
        "imgsz": 800,
        "source": "https://huggingface.co/iSEE-Laboratory/llmdet_tiny",
        "license": "Apache-2.0",
        "note": "shortest side 800, longest at most 1333 (1333x750 for 16:9); score = best phrase's max token probability, >= 0.05",
    },
    "owlv2-base": {
        "weights": "google/owlv2-base-patch16-ensemble",
        "params_m": 155.0,
        "imgsz": 960,
        "source": "https://huggingface.co/google/owlv2-base-patch16-ensemble",
        "license": "Apache-2.0",
        "note": "image padded to a square, then resized to 960x960",
    },
    "owlvit-base": {
        "weights": "google/owlvit-base-patch32",
        "params_m": 153.2,
        "imgsz": 768,
        "source": "https://huggingface.co/google/owlvit-base-patch32",
        "license": "Apache-2.0",
        "note": "image stretched to 768x768",
    },
    "omdet-turbo-tiny": {
        "weights": "omlab/omdet-turbo-swin-tiny-hf",
        "params_m": 115.4,
        "imgsz": 640,
        "source": "https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf",
        "license": "Apache-2.0",
        "note": "image stretched to 640x640; processor NMS at IoU 0.5",
    },
}

MIN_SCORE = 0.05
TOKEN_LABELS = ("grounding-dino-tiny", "grounding-dino-base", "llmdet-tiny")


def load(variant, device):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    if device == "cpu":
        torch.set_num_threads(4)
    repo = VARIANTS[variant]["weights"]
    net = AutoModelForZeroShotObjectDetection.from_pretrained(repo).to(device).eval()
    return {
        "variant": variant,
        "device": device,
        "processor": AutoProcessor.from_pretrained(repo),
        "net": net,
    }


def predict(model, image_bgr, prompts=None, boxes=None):
    import torch
    from PIL import Image

    phrases = [p.strip().lower() for p in prompts]
    height, width = image_bgr.shape[:2]
    image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    processor, net, variant = model["processor"], model["net"], model["variant"]

    if variant in TOKEN_LABELS:
        text = " . ".join(phrases) + " ."
    elif variant.startswith("owl"):
        text = [phrases]
    else:
        text = phrases
    inputs = processor(images=image, text=text, return_tensors="pt").to(model["device"])
    with torch.inference_mode():
        outputs = net(**inputs)

    if variant in TOKEN_LABELS:
        scores, labels, boxes = best_phrase(
            outputs, inputs["input_ids"][0], processor.tokenizer, phrases, width, height)
    else:
        # OWLv2 pads the image to a square at the bottom and right; its
        # post-processing scales boxes by max(height, width) for that.
        result = processor.post_process_grounded_object_detection(
            outputs, threshold=MIN_SCORE, target_sizes=[(height, width)], text_labels=[phrases],
        )[0]
        scores, labels, boxes = result["scores"].tolist(), result["text_labels"], result["boxes"].tolist()

    dets = []
    for label, score, box in zip(labels, scores, boxes):
        x1, y1 = max(0.0, box[0]), max(0.0, box[1])
        x2, y2 = min(float(width), box[2]), min(float(height), box[3])
        # Boxes wholly in OWLv2's padding have no area once clipped.
        if score < MIN_SCORE or x2 <= x1 or y2 <= y1:
            continue
        dets.append({"label": label, "score": float(score), "box": [x1, y1, x2, y2]})
    return dets


def best_phrase(outputs, input_ids, tokenizer, phrases, width, height):
    """Score, best phrase and pixel box for every Grounding DINO query.

    The prompt is "p1 . p2 . ... pn ." so phrase i spans the tokens between the
    (i-1)th and ith "." (after [CLS] for the first one).
    """
    import torch

    dots = (input_ids == tokenizer.convert_tokens_to_ids(".")).nonzero().flatten().tolist()
    assert len(dots) == len(phrases), "a prompt phrase contains a '.'"
    starts = [1] + [d + 1 for d in dots[:-1]]
    probs = outputs.logits[0].sigmoid()
    per_phrase = torch.stack([probs[:, a:b].max(-1).values for a, b in zip(starts, dots)], -1)
    scores, best = per_phrase.max(-1)
    cx, cy, w, h = outputs.pred_boxes[0].unbind(-1)
    boxes = torch.stack(
        [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], -1)
    return scores.tolist(), [phrases[i] for i in best.tolist()], boxes.tolist()
