"""
Offline accuracy evaluation of the live yolo11n pipeline detections.

Workflow:
  1. Load saved (jpg, json) pairs from the trial directory.
     The .json files contain the *live pipeline detections* produced by
     yolo11n during the collection run — these are what we evaluate.
  2. Run yolo26x on each .jpg to generate pseudo-ground-truth boxes.
  3. Feed live detections and pseudo-GT into TorchMetrics
     MeanAveragePrecision for verified mAP computation.
  4. Save results.json in the trial directory.

Usage:
    python evaluate_accuracy.py <trial_directory>

Example:
    python evaluate_accuracy.py /usecase-shared/eval/cloud-yolo11n-detect/trial-1

Metrics are pseudo-ground-truth based (yolo26x as reference, not human
annotations).

mAP is computed by torchmetrics.detection.MeanAveragePrecision
(Lightning AI / TorchMetrics library) — a widely used, verified
implementation of the COCO mAP standard.
"""

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

OPENCV_REPAIR_FLAG = "EVAL_OPENCV_REPAIR_ATTEMPTED"
OPENCV_PACKAGES = (
    "opencv-python",
    "opencv-contrib-python",
    "opencv-python-headless",
)

REFERENCE_MODEL = "yolo26x.pt"
CONF_THRESHOLD  = 0.7
IOU_THRESHOLD   = 0.5


# ---------------------------------------------------------------------------
# Bootstrap — guarded OpenCV self-repair (no infinite loop)
# ---------------------------------------------------------------------------

def _is_opencv_import_error(exc):
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).lower()
    return any(t in text for t in ("cv2", "opencv", "load_config_py3"))


def _repair_opencv_and_restart():
    print("Detected broken OpenCV. Reinstalling opencv-python-headless ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", *OPENCV_PACKAGES],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "--no-cache-dir", "opencv-python-headless>=4.8.0",
        ])
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Automatic OpenCV repair failed. Run manually:\n"
            f"  pip uninstall -y {' '.join(OPENCV_PACKAGES)}\n"
            "  pip install --no-cache-dir 'opencv-python-headless>=4.8.0'"
        ) from e
    os.environ[OPENCV_REPAIR_FLAG] = "1"
    print("Restarting ...")
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _load_deps():
    """Import Ultralytics and TorchMetrics, repairing OpenCV at most once."""
    try:
        from ultralytics import YOLO
    except Exception as exc:
        if _is_opencv_import_error(exc):
            if os.environ.get(OPENCV_REPAIR_FLAG) == "1":
                raise RuntimeError(
                    "Ultralytics still broken after OpenCV repair.\n"
                    f"Error: {exc}\n"
                    "Fix manually: pip install --no-cache-dir 'opencv-python-headless>=4.8.0'"
                ) from exc
            _repair_opencv_and_restart()
        raise RuntimeError(f"Failed to import Ultralytics: {exc}") from exc

    try:
        from torchmetrics.detection import MeanAveragePrecision
    except ImportError:
        print("Installing torchmetrics ...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "torchmetrics[detection]"
        ])
        from torchmetrics.detection import MeanAveragePrecision

    import torch
    return YOLO, MeanAveragePrecision, torch


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate(trial_path, YOLO, MeanAveragePrecision, torch):
    jpg_files = sorted(trial_path.glob("*.jpg"))
    if not jpg_files:
        print(f"No .jpg files found in {trial_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(jpg_files)} frames in {trial_path}")

    # ------------------------------------------------------------------
    # Step 1 — Load live detections from saved .json files
    # ------------------------------------------------------------------
    live = {}
    missing_json = 0
    for jpg in jpg_files:
        json_path = jpg.with_suffix(".json")
        if not json_path.exists():
            missing_json += 1
            live[jpg.stem] = []
            continue
        data = json.loads(json_path.read_text())
        live[jpg.stem] = data.get("detections", [])

    if missing_json:
        print(f"Warning: {missing_json}/{len(jpg_files)} frames have no .json — treated as no detections")

    # ------------------------------------------------------------------
    # Step 2 — Run yolo26x on every .jpg to build pseudo-GT
    # ------------------------------------------------------------------
    print(f"\nGenerating pseudo-GT with {REFERENCE_MODEL} (conf={CONF_THRESHOLD}) ...")
    ref_model = YOLO(REFERENCE_MODEL)

    gt = {}
    for i, jpg in enumerate(jpg_files):
        results = ref_model(str(jpg), conf=CONF_THRESHOLD, verbose=False)
        result  = results[0]
        names   = result.names or {}
        boxes   = []
        if result.boxes is not None:
            for box in result.boxes:
                boxes.append({
                    "label": names.get(int(box.cls[0]), str(int(box.cls[0]))),
                    "label_id": int(box.cls[0]),
                    "bbox": box.xyxy[0].tolist(),
                })
        gt[jpg.stem] = boxes
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(jpg_files)} frames labelled ...")

    # ------------------------------------------------------------------
    # Step 3 — Build class index
    # Union of GT and live classes so FPs against unseen-GT classes
    # are not silently dropped from the metric.
    # ------------------------------------------------------------------
    gt_labels   = {b["label"] for boxes in gt.values()   for b in boxes}
    live_labels = {d["label"] for dets  in live.values() for d in dets
                   if d["confidence"] >= CONF_THRESHOLD}
    all_labels  = sorted(gt_labels | live_labels)
    label_to_id = {lbl: i for i, lbl in enumerate(all_labels)}

    print(f"\nClasses evaluated: {all_labels}")

    # ------------------------------------------------------------------
    # Step 4 — Feed into TorchMetrics MeanAveragePrecision
    # ------------------------------------------------------------------
    metric = MeanAveragePrecision(iou_thresholds=[IOU_THRESHOLD], class_metrics=True)

    for stem in [jpg.stem for jpg in jpg_files]:
        frame_live = live.get(stem, [])
        frame_gt   = gt.get(stem, [])

        # Live detections — what the pipeline actually produced at runtime
        pred_boxes  = []
        pred_scores = []
        pred_labels = []
        for det in frame_live:
            if det["confidence"] < CONF_THRESHOLD:
                continue
            if det["label"] not in label_to_id:
                continue
            pred_boxes.append(det["bbox"])
            pred_scores.append(det["confidence"])
            pred_labels.append(label_to_id[det["label"]])

        # Pseudo-GT boxes from yolo26x
        gt_boxes  = []
        gt_labels_list = []
        for b in frame_gt:
            gt_boxes.append(b["bbox"])
            gt_labels_list.append(label_to_id[b["label"]])

        preds = [{
            "boxes":  torch.tensor(pred_boxes,  dtype=torch.float32) if pred_boxes  else torch.zeros((0, 4)),
            "scores": torch.tensor(pred_scores, dtype=torch.float32) if pred_scores else torch.zeros((0,)),
            "labels": torch.tensor(pred_labels, dtype=torch.int64)   if pred_labels else torch.zeros((0,), dtype=torch.int64),
        }]
        target = [{
            "boxes":  torch.tensor(gt_boxes,       dtype=torch.float32) if gt_boxes       else torch.zeros((0, 4)),
            "labels": torch.tensor(gt_labels_list, dtype=torch.int64)   if gt_labels_list else torch.zeros((0,), dtype=torch.int64),
        }]

        metric.update(preds, target)

    # ------------------------------------------------------------------
    # Step 5 — Compute and report results
    # ------------------------------------------------------------------
    print("\nComputing mAP (TorchMetrics) ...")
    result = metric.compute()

    map50    = round(float(result["map"]),    4)
    map50_95 = round(float(result.get("map_50", result["map"])), 4)

    # Per-class AP
    per_class_ap   = result.get("map_per_class",   [])
    per_class_prec = result.get("mar_100_per_class", [])  # TorchMetrics naming

    per_class_results = {}
    for i, lbl in enumerate(all_labels):
        ap = round(float(per_class_ap[i]),   4) if i < len(per_class_ap)   else 0.0
        per_class_results[lbl] = {"ap50": ap}

    print(f"\n{'Class':<20} {'AP@0.5':>10}")
    print("-" * 32)
    for lbl in sorted(per_class_results):
        print(f"{lbl:<20} {per_class_results[lbl]['ap50']:>10.4f}")
    print("-" * 32)
    print(f"{'mAP@0.5':<20} {map50:>10.4f}")

    print("\nTab-separated for Excel paste:")
    print("Class\tAP@0.5")
    for lbl in sorted(per_class_results):
        print(f"{lbl}\t{per_class_results[lbl]['ap50']:.4f}")
    print(f"mAP@0.5\t{map50:.4f}")

    print(f"\nFull TorchMetrics result dict: {result}")

    output = {
        "trial_dir":       str(trial_path),
        "reference_model": REFERENCE_MODEL,
        "rt_model":        "yolo11n (live pipeline detections from .json)",
        "map_library":     "torchmetrics.detection.MeanAveragePrecision",
        "conf_threshold":  CONF_THRESHOLD,
        "iou_threshold":   IOU_THRESHOLD,
        "note": (
            "AP is computed over live detections already filtered at runtime conf threshold. "
            "mAP reflects agreement with the reference model, not human-annotated ground truth."
        ),
        "total_frames": len(jpg_files),
        "missing_json": missing_json,
        "classes":      all_labels,
        "map50":        map50,
        "per_class":    per_class_results,
    }
    results_path = trial_path / "results.json"
    results_path.write_text(json.dumps(output, indent=2))
    print(f"\nResults saved to {results_path}")


def main():
    if len(sys.argv) != 2:
        print("Usage: python evaluate_accuracy.py <trial_directory>")
        sys.exit(1)

    try:
        YOLO, MeanAveragePrecision, torch = _load_deps()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    trial_path = Path(sys.argv[1]).resolve()
    if not trial_path.exists():
        print(f"Directory not found: {sys.argv[1]}", file=sys.stderr)
        sys.exit(1)

    evaluate(trial_path, YOLO, MeanAveragePrecision, torch)


if __name__ == "__main__":
    main()
