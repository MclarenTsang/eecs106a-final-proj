"""Timed run of one adapter variant on one frame set, on one device.

    python run_bench.py --adapter ultralytics_yolo --variant yolov8n --set reachy --device cpu

Loads the model (timed), runs --warmup predictions on the first frame, then
predicts every frame of DATA/frames/<set>/ once, timing each predict() call.
Writes DATA/results/<set>/<adapter>__<variant>__<device>.json (README.md).

box_prompt_seg adapters are prompted with the non-hard ground-truth boxes of
labels/<set>.json (--boxes-from labels) or with the detections at score
>= 0.45 of another prediction file (--boxes-from <file>); frames with no boxes
are skipped. The second case writes ...__<device>__boxes-<file stem>.json so
it does not overwrite the ground-truth-prompted run.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE_CONF = 0.45  # the live system's score threshold


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--set", required=True, help="frame set under DATA/frames/")
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    parser.add_argument("--boxes-from", default="labels",
                        help="box_prompt_seg only: 'labels' or a prediction json")
    parser.add_argument("--labels-dir", default=str(HERE / "labels"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8, help="torch CPU threads")
    return parser.parse_args()


def prompt_boxes(args, frame_names):
    """{frame name: [{"label", "box"}]} for a box_prompt_seg run."""
    if args.boxes_from == "labels":
        labels = json.loads((Path(args.labels_dir) / f"{args.set}.json").read_text())["frames"]
        return {
            name: [{"label": o["label"], "box": [float(v) for v in o["box"]]}
                   for o in labels.get(name, {}).get("objects", []) if not o.get("hard", False)]
            for name in frame_names
        }
    frames = json.loads(Path(args.boxes_from).read_text())["frames"]
    return {
        name: [{"label": d["label"], "box": [float(v) for v in d["box"]]}
               for d in frames.get(name, {}).get("dets", []) if d["score"] >= LIVE_CONF]
        for name in frame_names
    }


def main():
    args = parse_args()
    # Thread counts for the math libraries must be set before they load.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    sys.path.insert(0, str(HERE))
    import common  # sets cache folders before the model libraries load
    import numpy as np

    try:
        import torch
    except ImportError:
        torch = None
    cuda = args.device == "cuda" and torch is not None

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    adapter = common.load_adapter(args.adapter)
    family = adapter.FAMILY
    paths = common.list_frames(common.DATA / "frames" / args.set)
    if not paths:
        sys.exit(f"no frames in {common.DATA / 'frames' / args.set}")

    boxes, skipped = {}, []
    if family == "box_prompt_seg":
        boxes = prompt_boxes(args, [p.name for p in paths])
        skipped = [p.name for p in paths if not boxes[p.name]]
        paths = [p for p in paths if boxes[p.name]]
        if not paths:
            sys.exit("no frame has a prompt box")
    prompts = list(common.PROMPTS.values()) if family == "open_vocab" else None

    def pin_threads():
        # load() and libraries change this (ultralytics sets 8 on its first CPU predict).
        if torch is not None:
            torch.set_num_threads(args.threads)

    pin_threads()
    start = clock()
    model = adapter.load(args.variant, args.device)
    load_s = clock() - start
    pin_threads()

    def run(path, image):
        kwargs = {"boxes": boxes[path.name]} if family == "box_prompt_seg" else {}
        start = clock()
        dets = adapter.predict(model, image, prompts=prompts, **kwargs)
        return dets, (clock() - start) * 1000.0

    first = common.read_bgr(paths[0])
    for _ in range(args.warmup):
        run(paths[0], first)
    pin_threads()

    frames = {}
    for path in paths:
        image = common.read_bgr(path)
        dets, ms = run(path, image)
        frames[path.name] = {"ms": ms, "dets": dets}
        print(f"{path.name}: {ms:.1f} ms, {len(dets)} dets", flush=True)

    ms = np.array([f["ms"] for f in frames.values()])
    result = {
        "adapter": args.adapter, "variant": args.variant, "family": family,
        "device": args.device, "info": adapter.VARIANTS[args.variant],
        "load_s": load_s, "warmup": args.warmup,
        "timing_ms": {"median": float(np.median(ms)), "p90": float(np.percentile(ms, 90)),
                      "mean": float(ms.mean())},
        "set": args.set, "n_frames": len(frames),
        "torch_threads": torch.get_num_threads() if torch is not None else None,
        "python": platform.python_version(),
        "torch": torch.__version__ if torch is not None else None,
    }
    if cuda:
        result["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20
        result["gpu"] = torch.cuda.get_device_name()
    if family == "box_prompt_seg":
        result["boxes_from"] = "labels" if args.boxes_from == "labels" else Path(args.boxes_from).name
        result["skipped_frames"] = skipped
    result["frames"] = frames

    out_dir = common.DATA / "results" / args.set
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.adapter}__{args.variant}__{args.device}"
    if family == "box_prompt_seg" and args.boxes_from != "labels":
        stem += f"__boxes-{Path(args.boxes_from).stem}"
    out = out_dir / f"{stem}.json"
    tmp = out.with_suffix(".tmp")
    # default=float tolerates numpy scalars from an adapter.
    tmp.write_text(json.dumps(result, indent=1, default=float))
    tmp.replace(out)
    t = result["timing_ms"]
    print(f"{args.adapter}/{args.variant} {args.device} {args.set}: load {load_s:.1f} s, "
          f"{len(frames)} frames, median {t['median']:.1f} ms, p90 {t['p90']:.1f} ms -> {out}")


if __name__ == "__main__":
    main()
