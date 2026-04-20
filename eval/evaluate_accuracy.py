"""
Offline accuracy evaluation — compares real-time yolo11n detections against
yolo26x pseudo-ground-truth on saved frame/result pairs.

Usage:
    python evaluate_accuracy.py <trial_directory>

Example:
    python evaluate_accuracy.py /usecase-shared/eval/cloud-yolo11n-detect/trial-1

The trial directory must contain matched pairs: 000000.jpg + 000000.json, etc.

Output:
    - Per-class precision, recall, AP@0.5
    - Overall mAP@0.5
    - Printed as a table and saved as results.json in the trial directory
"""

import json
import os
import subprocess
import sys
from glob import glob
from pathlib import Path

try:
    from ultralytics import YOLO
except Exception:
    print("Setting up ultralytics with headless OpenCV ...")
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python"],
                          stderr=subprocess.DEVNULL)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "ultralytics", "opencv-python-headless"])
    from ultralytics import YOLO

REFERENCE_MODEL  = "yolo26x.pt"
CONF_THRESHOLD   = 0.7
IOU_THRESHOLD    = 0.5


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------
def compute_iou(boxA, boxB):
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter)


# ---------------------------------------------------------------------------
# Match detections for one frame
# ---------------------------------------------------------------------------
def match_detections(rt_dets, ref_dets, iou_thresh):
    """
    Match real-time detections against reference detections.
    Returns (tp, fp, fn) counts for this frame.

    rt_dets  : list of {"label": str, "bbox": [x1,y1,x2,y2]}
    ref_dets : list of {"label": str, "bbox": [x1,y1,x2,y2]}
    """
    matched_ref = set()
    tp = 0
    fp = 0

    for rt in rt_dets:
        best_iou = 0.0
        best_idx = -1
        for i, ref in enumerate(ref_dets):
            if i in matched_ref:
                continue
            if rt["label"] != ref["label"]:
                continue
            iou = compute_iou(rt["bbox"], ref["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_iou >= iou_thresh and best_idx >= 0:
            tp += 1
            matched_ref.add(best_idx)
        else:
            fp += 1

    fn = len(ref_dets) - len(matched_ref)
    return tp, fp, fn


# ---------------------------------------------------------------------------
# Run reference model on a frame
# ---------------------------------------------------------------------------
def run_reference(model, image_path):
    """Run yolo26x on an image and return detections in standard format."""
    results = model(image_path, conf=CONF_THRESHOLD, verbose=False)
    dets = []
    result = results[0]
    if result.boxes is None:
        return dets
    names = result.names or {}
    for box in result.boxes:
        cls_id = int(box.cls[0])
        xyxy = box.xyxy[0].tolist()
        dets.append({
            "label": names.get(cls_id, str(cls_id)),
            "bbox":  [round(c, 1) for c in xyxy],
        })
    return dets


# ---------------------------------------------------------------------------
# Load real-time detections from saved JSON
# ---------------------------------------------------------------------------
def load_rt_detections(json_path):
    """Load detections from a saved ai_data JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)
    dets = []
    for d in data.get("detections", []):
        if "bbox" in d and "label" in d:
            dets.append({"label": d["label"], "bbox": d["bbox"]})
    return dets


# ---------------------------------------------------------------------------
# Compute per-class AP from accumulated TP/FP/FN
# ---------------------------------------------------------------------------
def compute_metrics(class_stats):
    """
    class_stats: dict of label -> {"tp": int, "fp": int, "fn": int}
    Returns per-class precision/recall/AP and overall mAP.
    """
    results = {}
    ap_values = []

    for label, stats in sorted(class_stats.items()):
        tp = stats["tp"]
        fp = stats["fp"]
        fn = stats["fn"]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        # AP approximation: precision * recall (single operating point)
        ap = precision * recall

        results[label] = {
            "tp":        tp,
            "fp":        fp,
            "fn":        fn,
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "ap50":      round(ap, 4),
        }
        ap_values.append(ap)

    map50 = round(sum(ap_values) / len(ap_values), 4) if ap_values else 0.0
    return results, map50


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(trial_dir):
    trial_path = Path(trial_dir)
    if not trial_path.exists():
        print(f"Directory not found: {trial_dir}")
        sys.exit(1)

    jpg_files = sorted(glob(str(trial_path / "*.jpg")))
    if not jpg_files:
        print(f"No .jpg files found in {trial_dir}")
        sys.exit(1)

    pairs = []
    for jpg in jpg_files:
        json_path = jpg.replace(".jpg", ".json")
        if os.path.exists(json_path):
            pairs.append((jpg, json_path))

    if not pairs:
        print("No matched .jpg/.json pairs found.")
        sys.exit(1)

    print(f"Found {len(pairs)} pairs in {trial_dir}")
    print(f"Loading reference model: {REFERENCE_MODEL} (conf={CONF_THRESHOLD})")
    ref_model = YOLO(REFERENCE_MODEL)

    class_stats = {}
    skipped = 0

    for i, (jpg_path, json_path) in enumerate(pairs):
        rt_dets  = load_rt_detections(json_path)
        ref_dets = run_reference(ref_model, jpg_path)

        # Collect all class labels seen in this frame
        all_labels = set(d["label"] for d in rt_dets) | set(d["label"] for d in ref_dets)
        for label in all_labels:
            if label not in class_stats:
                class_stats[label] = {"tp": 0, "fp": 0, "fn": 0}

        if not rt_dets and not ref_dets:
            skipped += 1
            continue

        # Match per class
        for label in all_labels:
            rt_label  = [d for d in rt_dets  if d["label"] == label]
            ref_label = [d for d in ref_dets if d["label"] == label]
            tp, fp, fn = match_detections(rt_label, ref_label, IOU_THRESHOLD)
            class_stats[label]["tp"] += tp
            class_stats[label]["fp"] += fp
            class_stats[label]["fn"] += fn

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(pairs)} frames ...")

    print(f"\nSkipped {skipped} empty frames (no detections in either model)\n")

    per_class, map50 = compute_metrics(class_stats)

    # Print table
    print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'AP@0.5':>10} {'TP':>6} {'FP':>6} {'FN':>6}")
    print("-" * 70)
    for label, m in per_class.items():
        print(
            f"{label:<20} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} "
            f"{m['ap50']:>10.4f} "
            f"{m['tp']:>6} "
            f"{m['fp']:>6} "
            f"{m['fn']:>6}"
        )
    print("-" * 70)
    print(f"{'mAP@0.5':<20} {'':>10} {'':>10} {map50:>10.4f}")

    print("\nTab-separated for Excel paste:")
    print("Class\tPrecision\tRecall\tAP@0.5\tTP\tFP\tFN")
    for label, m in per_class.items():
        print(f"{label}\t{m['precision']:.4f}\t{m['recall']:.4f}\t{m['ap50']:.4f}\t{m['tp']}\t{m['fp']}\t{m['fn']}")
    print(f"mAP@0.5\t\t\t{map50:.4f}")

    # Save results.json
    output = {
        "trial_dir":       str(trial_path),
        "reference_model": REFERENCE_MODEL,
        "conf_threshold":  CONF_THRESHOLD,
        "iou_threshold":   IOU_THRESHOLD,
        "total_pairs":     len(pairs),
        "skipped_empty":   skipped,
        "per_class":       per_class,
        "map50":           map50,
    }
    results_path = trial_path / "results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python evaluate_accuracy.py <trial_directory>")
        sys.exit(1)
    main(sys.argv[1])
