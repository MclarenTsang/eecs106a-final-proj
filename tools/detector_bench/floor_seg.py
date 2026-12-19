"""Floor masks on recorded frames: learned segmenters against the project's colour model.

    python floor_seg.py --set reachy --variant segformer-b0 --device cpu --threads 8
    python floor_seg.py --set reachy --variant lab_colour --floor-ref <frame>:x1,y1,x2,y2

The ADE20K models (NVIDIA SegFormer, and Mask2Former as a non-NVIDIA reference)
call a pixel floor when its best walkable class (floor, rug) scores higher than
every other class. The margin between the two is computed at the network's
output size and upsampled bilinearly, which avoids resizing all 150 class maps.

`lab_colour` is the project's own tag-free detector (src/eye_perception,
obstacle_detector.py): floor_model() fits a robust Lab colour model to a crop of
bare floor, as the live node does with its `floor_reference` image, and a pixel
is an obstacle when it is more than 4 robust deviations away, after the node's
3x3 opening and its minimum component size (36 px, 5 rows).

Writes DATA/results/floor_seg/<set>/<variant>/<frame stem>.png (255 = floor) and
DATA/results/floor_seg/<set>/<variant>__<device>.json (ms per frame after 5 warm-ups).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src" / "eye_perception"))

import common  # noqa: E402  (sets cache folders before torch and transformers load)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

WALKABLE = ("floor", "rug")   # ADE20K classes a robot can drive on indoors
WARMUP = 5

VARIANTS = {
    "segformer-b0": {"hub": "nvidia/segformer-b0-finetuned-ade-512-512", "imgsz": 512,
                     "license": "NVIDIA Source Code License (SegFormer, non-commercial)"},
    "segformer-b2": {"hub": "nvidia/segformer-b2-finetuned-ade-512-512", "imgsz": 512,
                     "license": "NVIDIA Source Code License (SegFormer, non-commercial)"},
    "segformer-b4": {"hub": "nvidia/segformer-b4-finetuned-ade-512-512", "imgsz": 512,
                     "license": "NVIDIA Source Code License (SegFormer, non-commercial)"},
    "segformer-b5": {"hub": "nvidia/segformer-b5-finetuned-ade-640-640", "imgsz": 640,
                     "license": "NVIDIA Source Code License (SegFormer, non-commercial)"},
    "mask2former-swin-t": {"hub": "facebook/mask2former-swin-tiny-ade-semantic", "imgsz": 384,
                           "license": "other (not named on the model card)"},
    "lab_colour": {"hub": None, "imgsz": None, "license": "project code"},
}


def load(variant, device, threads):
    """Return (predict, info). predict(image_bgr) -> bool floor mask of the image's size."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    if device == "cpu":
        torch.set_num_threads(threads)
    hub = VARIANTS[variant]["hub"]
    processor = AutoImageProcessor.from_pretrained(hub)
    if variant.startswith("mask2former"):
        from transformers import Mask2FormerForUniversalSegmentation
        model = Mask2FormerForUniversalSegmentation.from_pretrained(hub)
    else:
        model = AutoModelForSemanticSegmentation.from_pretrained(hub)
    model.to(device).eval()
    names = model.config.id2label
    walkable = torch.tensor([names[i] in WALKABLE for i in range(len(names))], device=device)

    def predict(image_bgr):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model(**inputs)
            if variant.startswith("mask2former"):
                classes = out.class_queries_logits[0].softmax(-1)[:, :-1]   # drop "no object"
                scores = torch.einsum("qc,qhw->chw", classes, out.masks_queries_logits[0].sigmoid())
            else:
                scores = out.logits[0]
            margin = scores[walkable].amax(0) - scores[~walkable].amax(0)
            margin = torch.nn.functional.interpolate(
                margin[None, None], size=image_bgr.shape[:2], mode="bilinear", align_corners=False)
        return (margin[0, 0] > 0).cpu().numpy()

    info = {"params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "floor_classes": [names[i] for i in range(len(names)) if names[i] in WALKABLE]}
    return predict, info


def load_lab(floor_ref):
    """Return (predict, info, crop) for the live node's colour model.

    floor_ref is <frame path>:x1,y1,x2,y2, a crop of bare floor (the node reads the
    same kind of crop from its `floor_reference` file; the repo ships none).
    """
    from eye_perception.obstacle_detector import floor_model

    path, box = floor_ref.rsplit(":", 1)
    x1, y1, x2, y2 = (int(v) for v in box.split(","))
    crop = common.read_bgr(path)[y1:y2, x1:x2]
    median, scale = floor_model(crop)

    def predict(image_bgr):
        # Same steps as foreground_contacts() in obstacle_detector.py, which keeps the
        # mask inside the function, so they are repeated here: distance in robust units,
        # threshold 4, 3x3 opening, then the components it would look at (>= 36 px, >= 5 rows).
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        mask = (np.linalg.norm((lab - median) / scale, axis=-1) > 4).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = (stats[:, cv2.CC_STAT_AREA] >= 36) & (stats[:, cv2.CC_STAT_HEIGHT] >= 5)
        keep[0] = False
        return ~keep[labels]

    info = {"floor_ref": f"{Path(path).name}:{box}", "lab_median": median.round(2).tolist(),
            "lab_scale": np.asarray(scale).round(2).tolist()}
    return predict, info, crop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, help="frame set name, used for the output folder")
    parser.add_argument("--frames", help="frame folder (default DATA/frames/<set>)")
    parser.add_argument("--variant", required=True, choices=list(VARIANTS))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (8 for the final run)")
    parser.add_argument("--floor-ref", help="lab_colour only: <frame name>:x1,y1,x2,y2 of bare floor")
    args = parser.parse_args()
    if args.variant == "lab_colour" and (not args.floor_ref or args.device != "cpu"):
        parser.error("lab_colour runs on the CPU and needs --floor-ref <frame name>:x1,y1,x2,y2")

    cv2.setNumThreads(args.threads)
    frame_dir = Path(args.frames) if args.frames else common.DATA / "frames" / args.set
    frames = common.list_frames(frame_dir)
    out_dir = common.DATA / "results" / "floor_seg" / args.set
    mask_dir = out_dir / args.variant
    mask_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    if args.variant == "lab_colour":
        predict, info, crop = load_lab(str(frame_dir / args.floor_ref))
        cv2.imwrite(str(out_dir / "lab_colour__reference.png"), crop)
    else:
        predict, info = load(args.variant, args.device, args.threads)
    load_s = time.perf_counter() - start

    first = common.read_bgr(frames[0])
    for _ in range(WARMUP):
        predict(first)

    results = {}
    for path in frames:
        image = common.read_bgr(path)
        start = time.perf_counter()
        floor = predict(image)
        ms = (time.perf_counter() - start) * 1000.0
        cv2.imwrite(str(mask_dir / f"{path.stem}.png"), floor.astype(np.uint8) * 255)
        results[path.name] = {"ms": round(ms, 2), "floor_share": round(float(floor.mean()), 4)}
        print(f"{path.name}: {ms:.0f} ms, floor {floor.mean():.1%}")

    times = [r["ms"] for r in results.values()]
    timing = {"median": round(float(np.median(times)), 2), "p90": round(float(np.percentile(times, 90)), 2),
              "mean": round(float(np.mean(times)), 2)}   # as in run_bench.py
    record = {"variant": args.variant, "set": args.set, "device": args.device,
              "threads": args.threads, "info": {**VARIANTS[args.variant], **info},
              "load_s": round(load_s, 2), "warmup": WARMUP, "timing_ms": timing, "frames": results}
    (out_dir / f"{args.variant}__{args.device}.json").write_text(json.dumps(record, indent=1))
    print(f"{args.variant} on {args.device}: median {timing['median']} ms, masks in {mask_dir}")


if __name__ == "__main__":
    main()
