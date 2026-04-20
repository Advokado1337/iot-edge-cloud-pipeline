# Accuracy Evaluation — Frame Saving Design

## Overview

Latency evaluation and accuracy evaluation are separate runs with separate goals.

- **Latency run** — saving disabled, pure pipeline, used for G2G and G2A measurements
- **Accuracy collection run** — saving enabled, used to collect matched frame/result pairs for offline analysis

Never use a saving-enabled run as your official latency measurements.

---

## How It Works

The inference thread in `video-ai-service/app.py` already processes one frame at a time sequentially:

1. Pull frame from leaky queue
2. Run YOLO inference
3. **[NEW]** If saving enabled, enqueue `(frame, result)` to save queue
4. Repeat

A separate save worker thread drains the save queue and writes pairs to disk. The inference thread is never blocked by disk I/O — the enqueue operation is a lightweight in-memory handoff relative to inference time.

### Why pairing is guaranteed

Since the inference thread is single-threaded and sequential, the frame and result that get enqueued together always belong to the same inference cycle. No frame tagging or tracking is needed.

---

## Implementation Plan

### 1. Add environment variable flag

In `app.py`, read a flag at startup:

```python
SAVE_EVAL_FRAMES = os.getenv("SAVE_EVAL_FRAMES", "0") == "1"
SAVE_EVAL_PATH = os.getenv("SAVE_EVAL_PATH", "/data/eval")
```

### 2. Add save queue and worker thread

```python
import queue
import threading
import json

save_queue = queue.Queue()  # unbounded — evaluation runs are short

def save_worker():
    os.makedirs(SAVE_EVAL_PATH, exist_ok=True)
    counter = 0
    while True:
        item = save_queue.get()
        if item is None:  # shutdown signal
            break
        frame, result = item
        sample_id = f"{counter:06d}"
        # Save frame as JPEG to reduce memory footprint
        cv2.imwrite(f"{SAVE_EVAL_PATH}/{sample_id}.jpg", frame)
        # Save result as JSON
        with open(f"{SAVE_EVAL_PATH}/{sample_id}.json", "w") as f:
            json.dump(result, f)
        counter += 1

if SAVE_EVAL_FRAMES:
    save_thread = threading.Thread(target=save_worker, daemon=True)
    save_thread.start()
```

### 3. Enqueue in inference loop

After `result = model(frame)`, add:

```python
if SAVE_EVAL_FRAMES:
    save_queue.put((frame.copy(), serialize_result(result)))
```

Use `frame.copy()` to avoid the inference thread and save worker sharing the same buffer reference.

### 4. Add environment variable to Kubernetes yaml

In `k8s/video-ai-service.yaml`, add to the env section of whichever slot you want to evaluate:

```yaml
- name: SAVE_EVAL_FRAMES
  value: "1"
- name: SAVE_EVAL_PATH
  value: "/data/eval/slot-0"
```

Also add the persistent volume mount (currently missing from the yaml):

```yaml
volumeMounts:
  - name: use-case-shared
    mountPath: /data
volumes:
  - name: use-case-shared
    persistentVolumeClaim:
      claimName: use-case-shared
```

Verify the PVC name first: `kubectl get pvc -n ed5ge-rise-default`

---

## Offline Accuracy Evaluation

After a collection run, SSH into the cluster and run an offline script against the saved pairs:

1. Load each `{id}.jpg` and `{id}.json` pair
2. Run a larger reference model (e.g. `yolo11x.pt`) on the saved frame
3. Compare reference detections against saved real-time detections
4. Compute mAP or other accuracy metrics

The sequential sample IDs (`000000`, `000001`, ...) guarantee correct pairing — no timestamp parsing needed.

---

## Notes

- Save worker uses an unbounded queue — suitable for short evaluation runs
- Raw BGR frames are ~700KB each at 640x360; saving as JPEG reduces this to ~30-50KB
- Disable saving (`SAVE_EVAL_FRAMES=0`) for all official latency measurements
- Each slot can save to its own subdirectory under `/data/eval/` to avoid conflicts
