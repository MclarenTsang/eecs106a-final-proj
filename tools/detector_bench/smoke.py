"""Run one adapter variant on a few frames and check its output.

    python smoke.py --adapter ultralytics_yolo --variant yolov8n --frames <dir>

Prints the detections, checks them against the adapter contract in README.md
and writes overlay images to DATA/smoke_out/<adapter>__<variant>/.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402  (sets cache folders before the model libraries load)
import cv2  # noqa: E402


def check(dets, shape):
    height, width = shape[:2]
    assert isinstance(dets, list), "predict() must return a list"
    for det in dets:
        assert isinstance(det["label"], str) and det["label"] == det["label"].lower()
        assert 0.0 <= float(det["score"]) <= 1.0, det
        x1, y1, x2, y2 = (float(v) for v in det["box"])
        assert -2 <= x1 < x2 <= width + 2 and -2 <= y1 < y2 <= height + 2, det
        if det.get("contact") is not None:
            cx, cy = det["contact"]
            assert -2 <= cx <= width + 2 and -2 <= cy <= height + 2, det


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--variant")
    parser.add_argument("--frames", default=str(common.DATA / "frames_smoke"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--show", type=float, default=0.25, help="score cut for printing")
    args = parser.parse_args()

    adapter = common.load_adapter(args.adapter)
    assert adapter.FAMILY in common.FAMILIES, adapter.FAMILY
    variant = args.variant or next(iter(adapter.VARIANTS))
    out_dir = common.DATA / "smoke_out" / f"{args.adapter}__{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    model = adapter.load(variant, args.device)
    print(f"{args.adapter}/{variant} [{adapter.FAMILY}] loaded in {time.perf_counter() - start:.1f} s")

    prompts = list(common.PROMPTS.values()) if adapter.FAMILY == "open_vocab" else None
    for path in common.list_frames(args.frames):
        image = common.read_bgr(path)
        kwargs = {}
        if adapter.FAMILY == "box_prompt_seg":
            # No ground truth in a smoke test: prompt with one box in the image centre.
            height, width = image.shape[:2]
            kwargs["boxes"] = [
                {"label": "centre", "box": [width * 0.4, height * 0.4, width * 0.6, height * 0.6]}
            ]
        start = time.perf_counter()
        dets = adapter.predict(model, image, prompts=prompts, **kwargs)
        ms = (time.perf_counter() - start) * 1000.0
        check(dets, image.shape)
        shown = [d for d in dets if d["score"] >= args.show]
        print(f"{path.name}: {ms:.0f} ms, {len(dets)} raw, {len(shown)} at >= {args.show}")
        for det in sorted(shown, key=lambda d: -d["score"]):
            x1, y1, x2, y2 = (int(round(v)) for v in det["box"])
            print(f"    {det['label']:<22} {det['score']:.2f}  [{x1}, {y1}, {x2}, {y2}]")
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(image, f"{det['label']} {det['score']:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
            if det.get("contact") is not None:
                cv2.circle(image, tuple(int(round(v)) for v in det["contact"]), 4, (0, 0, 255), -1)
        cv2.imwrite(str(out_dir / path.name), image)
    print(f"overlays: {out_dir}")


if __name__ == "__main__":
    main()
