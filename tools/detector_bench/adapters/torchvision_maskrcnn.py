"""torchvision Mask R-CNN (ResNet-50 FPN v2, COCO weights).

Each detection carries the floor-contact pixel of its mask (probability
> 0.5) as well as its box. torchvision returns the masks at the input image's
resolution.
"""
import common

VENV = "shared"
FAMILY = "instance_seg"

VARIANTS = {
    "maskrcnn_resnet50_fpn_v2": {
        "weights": "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
        "params_m": 46.36,
        "imgsz": 800,
        "source": "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
        "license": "BSD-3-Clause",
        "note": "177.2 MiB; torchvision MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1. The model resizes "
                "the shorter side to 800 px with the longer side capped at 1333 px.",
    },
}


def load(variant, device):
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    if device == "cpu":
        torch.set_num_threads(4)
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    net = maskrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=len(weights.meta["categories"]), box_score_thresh=0.05
    )
    net.load_state_dict(weights.get_state_dict(progress=False, check_hash=True, model_dir=str(common.WEIGHTS)))
    net.eval().to(device)
    names = [name.lower() for name in weights.meta["categories"]]
    return {"net": net, "names": names, "device": device}


def predict(model, image_bgr, prompts=None, boxes=None):
    import torch

    rgb = torch.from_numpy(image_bgr[:, :, ::-1].copy()).to(model["device"])
    with torch.inference_mode():
        out = model["net"]([rgb.permute(2, 0, 1).float() / 255.0])[0]
        masks = (out["masks"][:, 0] > 0.5).cpu().numpy()
    dets = []
    for box, score, label, mask in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist(), masks):
        contact, area = common.mask_contact(mask)
        dets.append({
            "label": model["names"][label],
            "score": float(score),
            "box": [float(v) for v in box],
            "contact": contact,
            "mask_area": area,
        })
    return dets
