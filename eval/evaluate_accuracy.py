"""
Offline accuracy evaluation using Ultralytics built-in validator.

Workflow:
  1. Run yolo26x on saved JPGs to generate pseudo-GT label files
  2. Build a temporary YOLO validation dataset from those labels
  3. Run yolo11n.val() against pseudo-GT labels → standard mAP metrics
  4. Save results.json in the trial directory and clean up temp files

Usage:
    python evaluate_accuracy.py <trial_directory>

Example:
    python evaluate_accuracy.py /usecase-shared/eval/cloud-yolo11n-detect/trial-1

Metrics are still pseudo-ground-truth based (yolo26x, not human annotations).
Frame it in the thesis as: evaluation against a stronger reference model,
not as absolute benchmark accuracy.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from glob import glob
from pathlib import Path

try:
    import yaml
    from ultralytics import YOLO
except Exception:
    print("Setting up ultralytics with headless OpenCV ...")
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python"],
                          stderr=subprocess.DEVNULL)
    # Install headless first so ultralytics doesn't pull in the GUI build
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "pyyaml"])
    # Clear broken cv2 / ultralytics entries from the module cache
    import sys as _sys
    for _mod in list(_sys.modules.keys()):
        if "cv2" in _mod or "ultralytics" in _mod:
            del _sys.modules[_mod]
    import yaml
    from ultralytics import YOLO

REFERENCE_MODEL = "yolo26x.pt"
RT_MODEL        = "yolo11n.pt"
CONF_THRESHOLD  = 0.7
IOU_THRESHOLD   = 0.5
FRAME_WIDTH     = 640
FRAME_HEIGHT    = 360


def bbox_to_yolo(bbox, img_w, img_h):
    """Convert [x1, y1, x2, y2] pixel bbox to YOLO normalised format."""
    x1, y1, x2, y2 = bbox
    xc = (x1 + x2) / 2 / img_w
    yc = (y1 + y2) / 2 / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return xc, yc, w, h


def generate_pseudo_labels(ref_model, jpg_files, labels_dir):
    """Run yolo26x on all frames and write YOLO-format label files."""
    print(f"Generating pseudo-GT labels with {REFERENCE_MODEL} ...")
    for i, jpg_path in enumerate(jpg_files):
        results = ref_model(jpg_path, conf=CONF_THRESHOLD, verbose=False)
        result  = results[0]

        label_path = labels_dir / (Path(jpg_path).stem + ".txt")
        lines = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id       = int(box.cls[0])
                xyxy         = box.xyxy[0].tolist()
                xc, yc, w, h = bbox_to_yolo(xyxy, FRAME_WIDTH, FRAME_HEIGHT)
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        with open(label_path, "w") as f:
            f.write("\n".join(lines))

        if (i + 1) % 50 == 0:
            print(f"  Labelled {i + 1}/{len(jpg_files)} frames ...")


def main(trial_dir):
    trial_path = Path(trial_dir).resolve()
    if not trial_path.exists():
        print(f"Directory not found: {trial_dir}")
        sys.exit(1)

    jpg_files = sorted(glob(str(trial_path / "*.jpg")))
    if not jpg_files:
        print(f"No .jpg files found in {trial_dir}")
        sys.exit(1)

    print(f"Found {len(jpg_files)} frames in {trial_dir}")

    print(f"Loading reference model: {REFERENCE_MODEL}")
    ref_model = YOLO(REFERENCE_MODEL)
    names     = ref_model.names  # {0: 'person', 1: 'bicycle', ...}

    tmp_dir    = Path(tempfile.mkdtemp(prefix="eval_dataset_"))
    images_dir = tmp_dir / "images" / "val"
    labels_dir = tmp_dir / "labels" / "val"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    try:
        # Link images into the temp dataset (no copying)
        for jpg in jpg_files:
            os.symlink(jpg, images_dir / Path(jpg).name)

        generate_pseudo_labels(ref_model, jpg_files, labels_dir)

        # Write dataset YAML
        dataset_yaml = tmp_dir / "dataset.yaml"
        with open(dataset_yaml, "w") as f:
            yaml.dump({
                "path":  str(tmp_dir),
                "val":   "images/val",
                "nc":    len(names),
                "names": [names[i] for i in range(len(names))],
            }, f)

        # Run validation with the real-time model
        print(f"\nRunning validation: {RT_MODEL} vs pseudo-GT labels ...")
        rt_model = YOLO(RT_MODEL)
        metrics  = rt_model.val(
            data=str(dataset_yaml),
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            split="val",
            verbose=False,
            plots=False,
        )

        map50    = round(float(metrics.box.map50), 4)
        map50_95 = round(float(metrics.box.map),   4)

        # Per-class breakdown
        per_class = {}
        for i, cls_idx in enumerate(metrics.ap_class_index):
            label = names.get(int(cls_idx), str(cls_idx))
            per_class[label] = {
                "precision": round(float(metrics.box.p[i]),    4),
                "recall":    round(float(metrics.box.r[i]),    4),
                "ap50":      round(float(metrics.box.ap50[i]), 4),
            }

        # Print table
        print(f"\n{'Class':<20} {'Precision':>10} {'Recall':>10} {'AP@0.5':>10}")
        print("-" * 55)
        for label, m in sorted(per_class.items()):
            print(
                f"{label:<20} "
                f"{m['precision']:>10.4f} "
                f"{m['recall']:>10.4f} "
                f"{m['ap50']:>10.4f}"
            )
        print("-" * 55)
        print(f"{'mAP@0.5':<20} {'':>10} {'':>10} {map50:>10.4f}")
        print(f"{'mAP@0.5:0.95':<20} {'':>10} {'':>10} {map50_95:>10.4f}")

        print("\nTab-separated for Excel paste:")
        print("Class\tPrecision\tRecall\tAP@0.5")
        for label, m in sorted(per_class.items()):
            print(f"{label}\t{m['precision']:.4f}\t{m['recall']:.4f}\t{m['ap50']:.4f}")
        print(f"mAP@0.5\t\t\t{map50:.4f}")
        print(f"mAP@0.5:0.95\t\t\t{map50_95:.4f}")

        # Save results
        output = {
            "trial_dir":       str(trial_path),
            "reference_model": REFERENCE_MODEL,
            "rt_model":        RT_MODEL,
            "conf_threshold":  CONF_THRESHOLD,
            "iou_threshold":   IOU_THRESHOLD,
            "total_frames":    len(jpg_files),
            "map50":           map50,
            "map50_95":        map50_95,
            "per_class":       per_class,
        }
        results_path = trial_path / "results.json"
        with open(results_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {results_path}")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python evaluate_accuracy.py <trial_directory>")
        sys.exit(1)
    main(sys.argv[1])
