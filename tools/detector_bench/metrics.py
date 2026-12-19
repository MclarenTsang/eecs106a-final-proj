"""Score every prediction file of a frame set against labels/<set>.json.

    python metrics.py --sets reachy overhead
    python metrics.py --selftest

Writes DATA/results/<set>/metrics.json (everything) and metrics.csv (one row
per model variant). Matching, per frame and class: predictions in descending
score order, each takes the unmatched non-hard object of its class with the
highest IoU >= 0.5 (true positive); a prediction that matches none but has
IoU >= 0.5 with a hard object of its class is ignored; the rest are false
positives. Precision, recall and F1 are pooled over the COCO target classes;
"robot" is scored only for open_vocab models and reported on its own.
box_prompt_seg files get no detection scores (their boxes are given as input),
only the offset of the mask contact point from the prompt box.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import numpy as np  # noqa: E402

IOU = 0.5
LIVE = 0.45   # the live system's score threshold
FLOOR = 0.05  # lowest score adapters return; "found at all" uses it
COCO = [t for t in common.TARGETS if t != "robot"]
BASELINE = ("ultralytics_yolo", "yolov8n")


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gts, dets, cls):
    """Greedy matching of one class in one frame: [(det, "tp" | "fp" | "ignored")]."""
    objects = [g for g in gts if g["label"] == cls]
    taken = [False] * len(objects)
    out = []
    for det in sorted((d for d in dets if d["label"] == cls), key=lambda d: -d["score"]):
        overlaps = [(iou(det["box"], g["box"]), i) for i, g in enumerate(objects)]
        free = [(v, i) for v, i in overlaps if v >= IOU and not objects[i]["hard"] and not taken[i]]
        if free:
            taken[max(free)[1]] = True
            out.append((det, "tp"))
        elif any(v >= IOU and objects[i]["hard"] for v, i in overlaps):
            out.append((det, "ignored"))
        else:
            out.append((det, "fp"))
    return out


def counts(ranked, n_gt, threshold):
    """TP, FP, FN, precision, recall, F1 for predictions at score >= threshold."""
    tp = sum(1 for score, ok in ranked if score >= threshold and ok)
    fp = sum(1 for score, ok in ranked if score >= threshold and not ok)
    fn = n_gt - tp
    return {
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / n_gt if n_gt else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def best_f1(ranked, n_gt):
    """counts() at the score threshold with the highest F1 (highest threshold on ties)."""
    best = None
    for threshold in sorted({score for score, _ in ranked}, reverse=True):
        c = counts(ranked, n_gt, threshold)
        if c["f1"] is not None and (best is None or c["f1"] > best["f1"]):
            best = c
    return best


def average_precision(ranked, n_gt):
    """Area under the precision-recall curve with precision made non-increasing."""
    if n_gt == 0:
        return None
    recall, precision, tp = [0.0], [0.0], 0
    for i, (_, ok) in enumerate(sorted(ranked, key=lambda r: -r[0]), 1):
        tp += ok
        recall.append(tp / n_gt)
        precision.append(tp / i)
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    return sum((recall[i] - recall[i - 1]) * precision[i] for i in range(1, len(recall)))


def offset(det):
    """Mask contact minus box bottom-centre ((x1 + x2) / 2, y2), in pixels."""
    x1, _, x2, y2 = det["box"]
    return det["contact"][0] - (x1 + x2) / 2, det["contact"][1] - y2


def offset_stats(offsets):
    if not offsets:
        return {"n": 0}
    a = np.array(offsets, dtype=float)
    dx, dy, dist = np.abs(a[:, 0]), np.abs(a[:, 1]), np.hypot(a[:, 0], a[:, 1])
    return {
        "n": len(a),
        "dx_median": float(np.median(dx)), "dx_p90": float(np.percentile(dx, 90)),
        "dy_median": float(np.median(dy)), "dy_p90": float(np.percentile(dy, 90)),
        "dist_median": float(np.median(dist)), "dist_p90": float(np.percentile(dist, 90)),
        "dx_signed_median": float(np.median(a[:, 0])), "dy_signed_median": float(np.median(a[:, 1])),
    }


def ratio(num, den):
    return num / den if den else None


def read_objects(frame):
    return [{"label": common.canonical(o["label"]), "box": [float(v) for v in o["box"]],
             "hard": bool(o.get("hard", False))} for o in frame["objects"]]


def read_dets(frame):
    return [{"label": common.canonical(d["label"]), "score": float(d["score"]),
             "box": [float(v) for v in d["box"]], "contact": d.get("contact"),
             "has_mask": "contact" in d}
            for d in (frame or {}).get("dets", []) if float(d["score"]) >= FLOOR]


def score_detections(label_frames, pred_frames, classes):
    """Detection scores of one prediction file. classes: the target classes to score."""
    per = {c: {"n_gt": 0, "ranked": [], "found": 0, "mislabelled": 0, "offsets": [], "no_mask": 0}
           for c in classes}
    confusions = {}
    for name in sorted(label_frames):
        gts = read_objects(label_frames[name])
        dets = read_dets(pred_frames.get(name))
        for cls in classes:
            s = per[cls]
            for det, outcome in match(gts, dets, cls):
                if outcome == "ignored":
                    continue
                s["ranked"].append((det["score"], outcome == "tp"))
                if outcome == "tp" and det["score"] >= LIVE and det["has_mask"]:
                    if det["contact"] is None:
                        s["no_mask"] += 1
                    else:
                        s["offsets"].append(offset(det))
            for g in gts:
                if g["label"] != cls or g["hard"]:
                    continue
                s["n_gt"] += 1
                overlap = [d for d in dets if iou(d["box"], g["box"]) >= IOU]
                if any(d["label"] == cls for d in overlap):
                    s["found"] += 1
                elif overlap:
                    s["mislabelled"] += 1
                    top = max(overlap, key=lambda d: d["score"])
                    entry = confusions.setdefault((cls, top["label"]), {"count": 0, "scores": []})
                    entry["count"] += 1
                    entry["scores"].append(top["score"])

    classes_out = {}
    for cls, s in per.items():
        at = counts(s["ranked"], s["n_gt"], LIVE)
        classes_out[cls] = {
            "n_gt": s["n_gt"], "ap50": average_precision(s["ranked"], s["n_gt"]),
            "recall_045": at["recall"], "precision_045": at["precision"],
            "tp_045": at["tp"], "fp_045": at["fp"],
            "found_at_all": ratio(s["found"], s["n_gt"]),
            "mislabelled": ratio(s["mislabelled"], s["n_gt"]),
            "contact": offset_stats(s["offsets"]), "tp_045_without_mask": s["no_mask"],
        }

    def pooled(group):
        ranked = [r for c in group for r in per[c]["ranked"]]
        n_gt = sum(per[c]["n_gt"] for c in group)
        aps = {c: classes_out[c]["ap50"] for c in group if per[c]["n_gt"]}
        best = best_f1(ranked, n_gt)
        if best is not None:
            best["tuned_on_same_frames"] = True
        return {
            "n_gt": n_gt, "at_045": counts(ranked, n_gt, LIVE), "best_f1": best,
            "map50": float(np.mean(list(aps.values()))) if aps else None,
            "map50_classes": sorted(aps),
            "found_at_all": ratio(sum(per[c]["found"] for c in group), n_gt),
            "mislabelled": ratio(sum(per[c]["mislabelled"] for c in group), n_gt),
            "contact": offset_stats([o for c in group for o in per[c]["offsets"]]),
        }

    return {
        "classes": classes_out,
        "coco": pooled([c for c in classes if c in COCO]),
        "robot": pooled(["robot"]) if "robot" in classes else None,
        "confusions": [
            {"true": t, "pred": p, "count": e["count"], "max_score": max(e["scores"])}
            for (t, p), e in sorted(confusions.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
        ],
    }


def score_prompted(pred_frames):
    """box_prompt_seg: offset of each mask contact from its prompt box, per target class."""
    offsets = {c: [] for c in common.TARGETS}
    no_mask = 0
    for frame in pred_frames.values():
        for det in read_dets(frame):
            if det["label"] not in offsets:
                continue
            if det["contact"] is None:
                no_mask += 1
            else:
                offsets[det["label"]].append(offset(det))
    return {
        "coco": offset_stats([o for c in COCO for o in offsets[c]]),
        "classes": {c: offset_stats(v) for c, v in offsets.items() if v},
        "boxes_without_mask": no_mask,
    }


def score_file(pred, labels):
    label_frames = labels["frames"]
    pred_frames = pred["frames"]
    out = {
        "adapter": pred["adapter"], "variant": pred["variant"], "family": pred["family"],
        "device": pred["device"], "boxes_from": pred.get("boxes_from"),
        "n_frames_scored": len(label_frames),
        "missing_frames": sorted(set(label_frames) - set(pred_frames)),
        "unlabelled_frames": sorted(set(pred_frames) - set(label_frames)),
    }
    if pred["family"] == "box_prompt_seg":
        out["n_frames_scored"] = len(pred_frames)
        out["prompted"] = score_prompted(pred_frames)
        return out
    classes = common.TARGETS if pred["family"] == "open_vocab" else COCO
    out.update(score_detections(label_frames, pred_frames, classes))
    return out


def timing(pred):
    t = {"ms_median": pred["timing_ms"]["median"], "ms_p90": pred["timing_ms"]["p90"],
         "ms_mean": pred["timing_ms"]["mean"], "load_s": pred["load_s"],
         "n_frames": pred.get("n_frames"), "warmup": pred.get("warmup"),
         "torch_threads": pred.get("torch_threads")}
    if pred["device"] == "cuda":
        t["peak_gpu_mb"] = pred.get("peak_gpu_mb")
        t["gpu"] = pred.get("gpu")
    return t


def join(preds, scores):
    """One row per model variant: timing from its cpu and cuda files, scores from one of them."""
    groups = {}
    for name, pred in preds.items():
        key = (pred["adapter"], pred["variant"], pred.get("boxes_from") or "")
        groups.setdefault(key, {})[pred["device"]] = name
    rows = []
    for (adapter, variant, boxes_from), files in sorted(groups.items()):
        scored = files.get("cpu") or files.get("cuda")
        first = preds[scored]
        info = first["info"]
        row = {
            "model": f"{adapter}/{variant}" + (f" (boxes: {boxes_from})" if boxes_from else ""),
            "adapter": adapter, "variant": variant, "family": first["family"],
            "boxes_from": boxes_from or None, "baseline": (adapter, variant) == BASELINE,
            "params_m": info.get("params_m"), "imgsz": info.get("imgsz"),
            "license": info.get("license"), "source": info.get("source"), "note": info.get("note"),
            "cpu": timing(preds[files["cpu"]]) if "cpu" in files else None,
            "cuda": timing(preds[files["cuda"]]) if "cuda" in files else None,
            "files": files, "scored_device": preds[scored]["device"],
        }
        s = scores[scored]
        if first["family"] == "box_prompt_seg":
            row["prompted"] = s["prompted"]
        else:
            row.update({k: s[k] for k in ("classes", "coco", "robot", "confusions")})
            other = files.get("cuda") if scored == files.get("cpu") else None
            if other:
                o = scores[other]["coco"]
                row["other_device"] = {"device": "cuda", "f1_045": o["at_045"]["f1"], "map50": o["map50"]}
        rows.append(row)
    return rows


def csv_row(set_name, row):
    def get(d, *keys):
        for k in keys:
            if d is None:
                return None
            d = d.get(k)
        return d

    out = {
        "set": set_name, "model": row["model"], "family": row["family"], "baseline": row["baseline"],
        "params_m": row["params_m"], "imgsz": row["imgsz"], "license": row["license"],
        "cpu_ms_median": get(row, "cpu", "ms_median"), "cpu_ms_p90": get(row, "cpu", "ms_p90"),
        "cpu_load_s": get(row, "cpu", "load_s"), "cpu_threads": get(row, "cpu", "torch_threads"),
        "gpu_ms_median": get(row, "cuda", "ms_median"), "gpu_ms_p90": get(row, "cuda", "ms_p90"),
        "gpu_load_s": get(row, "cuda", "load_s"), "peak_gpu_mb": get(row, "cuda", "peak_gpu_mb"),
        "scored_device": row["scored_device"],
    }
    if row["family"] == "box_prompt_seg":
        c = row["prompted"]["coco"]
    else:
        at, best = row["coco"]["at_045"], row["coco"]["best_f1"]
        out.update({
            "precision_045": at["precision"], "recall_045": at["recall"], "f1_045": at["f1"],
            "best_f1_threshold_tuned_on_same_frames": get(best, "threshold"),
            "precision_best": get(best, "precision"), "recall_best": get(best, "recall"),
            "f1_best": get(best, "f1"), "map50": row["coco"]["map50"],
            "found_at_all": row["coco"]["found_at_all"], "mislabelled": row["coco"]["mislabelled"],
            "robot_ap50": get(row, "robot", "map50"), "robot_recall_045": get(row, "robot", "at_045", "recall"),
            "robot_found_at_all": get(row, "robot", "found_at_all"),
        })
        for cls in COCO:
            out[f"ap50_{cls}"] = row["classes"][cls]["ap50"]
            out[f"recall_045_{cls}"] = row["classes"][cls]["recall_045"]
        c = row["coco"]["contact"]
    out.update({f"contact_{k}": c.get(k) for k in (
        "n", "dx_median", "dx_p90", "dy_median", "dy_p90", "dist_median", "dist_p90")})
    return out


def score_set(set_name, labels_dir):
    results = common.DATA / "results" / set_name
    labels_path = Path(labels_dir) / f"{set_name}.json"
    if not results.is_dir() or not labels_path.exists():
        print(f"{set_name}: skipped (missing {results if not results.is_dir() else labels_path})")
        return
    labels = json.loads(labels_path.read_text())
    preds = {}
    for path in sorted(results.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "adapter" in data and "frames" in data:
            preds[path.name] = data
    scores = {name: score_file(pred, labels) for name, pred in preds.items()}
    rows = join(preds, scores)

    objects = [o for f in labels["frames"].values() for o in read_objects(f)]
    summary = {
        "n_frames": len(labels["frames"]),
        "objects": {c: sum(1 for o in objects if o["label"] == c and not o["hard"]) for c in common.TARGETS},
        "hard_objects": {c: sum(1 for o in objects if o["label"] == c and o["hard"]) for c in common.TARGETS},
    }
    out = {
        "set": set_name, "labels_file": str(labels_path), "labels": summary,
        "settings": {"iou": IOU, "live_threshold": LIVE, "score_floor": FLOOR,
                     "coco_targets": COCO, "baseline": "/".join(BASELINE)},
        "models": rows, "files": scores,
    }
    (results / "metrics.json").write_text(json.dumps(out, indent=1))
    table = [csv_row(set_name, r) for r in rows]
    fields = list(dict.fromkeys(k for r in table for k in r))
    with open(results / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)

    def fmt(v, spec=".3f"):
        return "n/a" if v is None else format(v, spec)

    print(f"{set_name}: {summary['n_frames']} labelled frames, {len(preds)} prediction files")
    for r in table:
        print(f"  {r['model']:<42} F1@0.45 {fmt(r.get('f1_045'))}  AP50 {fmt(r.get('map50'))}  "
              f"cpu {fmt(r['cpu_ms_median'], '.1f')} ms  gpu {fmt(r['gpu_ms_median'], '.1f')} ms")
    print(f"  -> {results / 'metrics.json'}, metrics.csv")


def selftest():
    """Checks of the matcher and scores on synthetic frames."""
    def frame(*objects):
        return {"size": [100, 100], "objects": [
            {"label": label, "box": box, "hard": hard} for label, box, hard in objects]}

    def dets(*items):
        return {"dets": [{"label": label, "score": score, "box": box} for label, score, box in items]}

    A, B, C = [10, 10, 30, 30], [50, 50, 80, 90], [5, 60, 25, 95]
    labels = {"f1": frame(("apple", A, False), ("cup", B, False)), "f2": frame(("bottle", C, False))}

    # Perfect predictions: P = R = F1 = AP = 1.
    s = score_detections(labels, {"f1": dets(("apple", 0.9, A), ("mug", 0.8, B)),
                                  "f2": dets(("bottle", 0.7, C))}, COCO)
    at = s["coco"]["at_045"]
    assert (at["precision"], at["recall"], at["f1"]) == (1.0, 1.0, 1.0), at
    assert s["coco"]["map50"] == 1.0 and s["coco"]["found_at_all"] == 1.0, s["coco"]

    # A wrong-label box on the apple: a miss, counted as located but mislabelled.
    s = score_detections(labels, {"f1": dets(("sports ball", 0.8, A), ("cup", 0.9, B)),
                                  "f2": dets(("bottle", 0.9, C))}, COCO)
    assert s["classes"]["apple"]["recall_045"] == 0.0 and s["classes"]["apple"]["mislabelled"] == 1.0
    assert s["coco"]["at_045"]["precision"] == 1.0 and abs(s["coco"]["mislabelled"] - 1 / 3) < 1e-9
    assert s["confusions"][0]["true"] == "apple" and s["confusions"][0]["pred"] == "sports ball"

    # Hard objects: not required, and a prediction on one is neither TP nor FP.
    hard = {"f1": frame(("apple", A, False), ("cup", B, True))}
    s = score_detections(hard, {"f1": dets(("apple", 0.9, A), ("cup", 0.9, B))}, COCO)
    at = s["coco"]["at_045"]
    assert (at["tp"], at["fp"], at["fn"], s["coco"]["n_gt"]) == (1, 0, 0, 1), at
    assert s["classes"]["cup"]["n_gt"] == 0 and s["classes"]["cup"]["ap50"] is None

    # Duplicates are false positives; the higher score takes the object; low IoU is a miss.
    shifted = [A[0] + 12, A[1], A[2] + 12, A[3]]  # IoU 8/32 with A
    s = score_detections({"f1": frame(("apple", A, False))},
                         {"f1": dets(("apple", 0.6, A), ("apple", 0.9, A), ("apple", 0.95, shifted))}, COCO)
    assert (s["coco"]["at_045"]["tp"], s["coco"]["at_045"]["fp"]) == (1, 2), s["coco"]["at_045"]

    # AP and best-F1 on a known ranking: TP 0.9, FP 0.8, TP 0.7 with 2 objects.
    ranked = [(0.9, True), (0.8, False), (0.7, True)]
    assert abs(average_precision(ranked, 2) - (0.5 * 1 + 0.5 * 2 / 3)) < 1e-9
    best = best_f1(ranked, 2)
    assert best["threshold"] == 0.7 and abs(best["f1"] - 0.8) < 1e-9, best

    # Scores below the floor are dropped, so "found at all" needs score >= 0.05.
    s = score_detections({"f1": frame(("apple", A, False))}, {"f1": dets(("apple", 0.04, A))}, COCO)
    assert s["coco"]["found_at_all"] == 0.0

    # "robot" is scored only when asked (open_vocab), and never in the COCO pool.
    robot = {"f1": frame(("robot", B, False), ("apple", A, False))}
    pred = {"f1": dets(("small wheeled robot", 0.8, B), ("apple", 0.8, A))}
    s = score_detections(robot, pred, common.TARGETS)
    assert s["robot"]["at_045"]["recall"] == 1.0 and s["coco"]["n_gt"] == 1
    assert score_detections(robot, pred, COCO)["robot"] is None

    # Contact offset from the box bottom-centre, for true positives at 0.45 only.
    pred = {"f1": {"dets": [{"label": "apple", "score": 0.9, "box": A, "contact": [22.0, 27.0]},
                            {"label": "cup", "score": 0.3, "box": B, "contact": [0.0, 0.0]}]}}
    c = score_detections(labels, pred, COCO)["coco"]["contact"]
    assert c["n"] == 1 and (c["dx_median"], c["dy_median"]) == (2.0, 3.0) and c["dy_signed_median"] == -3.0
    assert abs(c["dist_median"] - 13 ** 0.5) < 1e-9
    print("metrics selftest: all checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=["reachy", "overhead"])
    parser.add_argument("--labels-dir", default=str(HERE / "labels"))
    parser.add_argument("--selftest", action="store_true", help="check the matcher on synthetic data")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    for set_name in args.sets:
        score_set(set_name, args.labels_dir)


if __name__ == "__main__":
    main()
