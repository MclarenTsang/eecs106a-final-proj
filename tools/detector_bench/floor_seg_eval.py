"""Score the floor masks from floor_seg.py: object coverage and false alarms on bare floor.

    python floor_seg_eval.py --set reachy
    python floor_seg_eval.py --set smoke --labels-dir <DATA>/labels_selftest \
        --frames <DATA>/frames_smoke --overlays <DATA>/smoke_out/floor_seg

Reads DATA/results/floor_seg/<set>/<variant>/*.png (255 = floor), the object
boxes in <labels-dir>/<set>.json and the bare-floor polygons in
<labels-dir>/floor_regions.json.

Object coverage: for each non-hard box, the share of its pixels marked
not-floor. The object counts as seen as an obstacle when the share is >= 0.5.
A box also holds some floor around the object, so a perfect mask scores below 1.
Free-floor false alarms: the share of polygon pixels marked not-floor, pooled
over all frames, and the worst frame.

Writes DATA/results/floor_seg/<set>_eval.json and <set>_eval.md.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from floor_seg import VARIANTS  # noqa: E402

SEEN = 0.5


def read_json(path):
    if not path.exists():
        print(f"missing {path}: skipped")
        return {}
    return json.loads(path.read_text())


def read_floor(mask_dir, name, size):
    mask = cv2.imread(str(mask_dir / f"{Path(name).stem}.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    assert [mask.shape[1], mask.shape[0]] == list(size), (mask_dir, name, mask.shape, size)
    return mask > 127


def box_share(obstacle, box):
    """Share of the box's pixels (clipped to the image) marked not-floor."""
    h, w = obstacle.shape
    x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x2, y2 = min(w, int(round(box[2]))), min(h, int(round(box[3])))
    return float(obstacle[y1:y2, x1:x2].mean())


def region_mask(shape, polygons):
    region = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(region, [np.rint(p).astype(np.int32) for p in polygons], 1)
    return region.astype(bool)


def summary(items):
    shares = [o["share"] for o in items]
    return {"n": len(items), "seen": sum(o["seen"] for o in items),
            "mean_share": round(float(np.mean(shares)), 3) if shares else None}


def evaluate(mask_dir, labels, regions):
    objects, alarms, missing = [], {}, []
    for name, frame in labels.items():
        floor = read_floor(mask_dir, name, frame["size"])
        if floor is None:
            missing.append(name)
            continue
        for obj in frame["objects"]:
            if not obj["hard"]:
                share = box_share(~floor, obj["box"])
                objects.append({"frame": name, "label": obj["label"], "box": obj["box"],
                                "share": round(share, 3), "seen": share >= SEEN})
    for name, frame in regions.items():
        floor = read_floor(mask_dir, name, frame["size"])
        if floor is None:
            missing.append(name)
            continue
        region = region_mask(floor.shape, frame["polygons"])
        alarms[name] = (int((~floor & region).sum()), int(region.sum()))
    classes = sorted({o["label"] for o in objects})
    marked, total = (sum(a[i] for a in alarms.values()) for i in (0, 1))
    per_frame = {name: round(m / t, 4) for name, (m, t) in alarms.items()}
    return {
        "objects": {"overall": summary(objects),
                    "by_class": {c: summary([o for o in objects if o["label"] == c]) for c in classes},
                    "items": objects},
        "free_floor": {"pooled": round(marked / total, 4) if total else None,
                       "pixels": total, "per_frame": per_frame},
        "missing_masks": sorted(set(missing)),
    }


def draw(image, floor, objects, polygons):
    """Not-floor tinted red, bare-floor polygons in cyan, boxes green (seen) or magenta."""
    out = image.copy()
    red = np.zeros_like(out)
    red[:] = (0, 0, 255)
    out[~floor] = cv2.addWeighted(image, 0.55, red, 0.45, 0)[~floor]
    thick = max(1, image.shape[1] // 400)
    cv2.polylines(out, [np.rint(p).astype(np.int32) for p in polygons], True, (255, 255, 0), thick)
    for obj in objects:
        x1, y1, x2, y2 = (int(round(v)) for v in obj["box"])
        colour = (0, 220, 0) if obj["seen"] else (255, 0, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        cv2.putText(out, f"{obj['label']} {obj['share']:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thick, colour, thick, cv2.LINE_AA)
    return out


def table(set_name, results):
    classes = sorted({c for r in results.values() for c in r["objects"]["by_class"]})
    head = ["variant", "CPU ms", "CUDA ms", "objects seen", *classes, "free floor marked obstacle",
            "worst frame"]
    lines = [f"Floor segmentation, set `{set_name}`. Objects: seen when >= {SEEN:.0%} of the box "
             "is marked not-floor (seen / labelled). Free floor: share of bare-floor polygon "
             "pixels marked not-floor (lower is better). ms: median per frame "
             "(CPU threads in brackets).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for variant, r in results.items():
        t = r["timing_ms"]
        ms = [f"{t['cpu']['median']:.0f} ({t['cpu']['threads']})" if "cpu" in t else "-",
              f"{t['cuda']['median']:.0f}" if "cuda" in t else "-"]
        obj = r["objects"]
        seen = (f"{obj['overall']['seen']}/{obj['overall']['n']}" if obj["overall"]["n"] else "-")
        per_class = [f"{obj['by_class'][c]['seen']}/{obj['by_class'][c]['n']}"
                     if c in obj["by_class"] else "-" for c in classes]
        free = r["free_floor"]
        pooled = f"{free['pooled']:.1%}" if free["pooled"] is not None else "-"
        worst = (max(free["per_frame"].items(), key=lambda kv: kv[1]) if free["per_frame"] else None)
        worst = f"{worst[1]:.1%} ({worst[0]})" if worst else "-"
        lines.append("| " + " | ".join([variant, *ms, seen, *per_class, pooled, worst]) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--labels-dir", default=str(HERE / "labels"),
                        help="folder with <set>.json and floor_regions.json")
    parser.add_argument("--frames", help="frame folder for --overlays (default DATA/frames/<set>)")
    parser.add_argument("--overlays", help="write overlay images to this folder")
    args = parser.parse_args()

    out_dir = common.DATA / "results" / "floor_seg" / args.set
    labels_dir = Path(args.labels_dir)
    labels = read_json(labels_dir / f"{args.set}.json").get("frames", {})
    regions = read_json(labels_dir / "floor_regions.json")
    if regions and regions.get("set") != args.set:
        print(f"floor_regions.json is for set {regions.get('set')!r}, not {args.set!r}: skipped")
        regions = {}
    regions = regions.get("frames", {})

    results = {}
    for variant in VARIANTS:
        mask_dir = out_dir / variant
        if not mask_dir.is_dir():
            continue
        result = evaluate(mask_dir, labels, regions)
        result["timing_ms"] = {}
        for device in ("cpu", "cuda"):
            run = out_dir / f"{variant}__{device}.json"
            if run.exists():
                record = json.loads(run.read_text())
                result["timing_ms"][device] = {**record["timing_ms"], "threads": record["threads"]}
        results[variant] = result
        if result["missing_masks"]:
            print(f"{variant}: no mask for {result['missing_masks']}")
        if args.overlays:
            frame_dir = Path(args.frames) if args.frames else common.DATA / "frames" / args.set
            overlay_dir = Path(args.overlays) / variant
            overlay_dir.mkdir(parents=True, exist_ok=True)
            for name in sorted(set(labels) | set(regions)):
                size = (labels.get(name) or regions[name])["size"]
                floor = read_floor(mask_dir, name, size)
                if floor is None:
                    continue
                objects = [o for o in result["objects"]["items"] if o["frame"] == name]
                polygons = regions.get(name, {}).get("polygons", [])
                image = draw(common.read_bgr(frame_dir / name), floor, objects, polygons)
                cv2.imwrite(str(overlay_dir / name), image)

    record = {"set": args.set, "seen_threshold": SEEN, "labels": str(labels_dir),
              "variants": results}
    (out_dir.parent / f"{args.set}_eval.json").write_text(json.dumps(record, indent=1))
    markdown = table(args.set, results)
    (out_dir.parent / f"{args.set}_eval.md").write_text(markdown)
    print(markdown)
    for variant, r in results.items():
        items = ", ".join(f"{o['label']} {o['share']:.2f}" for o in r["objects"]["items"])
        print(f"{variant}: box shares not-floor: {items}")
        print(f"    free floor per frame: {r['free_floor']['per_frame']}")


if __name__ == "__main__":
    main()
