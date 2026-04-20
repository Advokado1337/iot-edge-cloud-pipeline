# Accuracy Evaluation — Frame Saving Design

## Overview

Latency evaluation and accuracy evaluation are separate runs with separate goals.

- **Latency run** — saving disabled, pure pipeline, used for G2G and G2A measurements
- **Accuracy collection run** — saving enabled, used to collect matched frame/result pairs for offline analysis

Never use a saving-enabled run as your official latency measurements.

---

## How It Works

The inference loop in `video-ai-service/app.py` (`process_frames()`) processes one frame at a time sequentially:

1. Pull latest frame from shared buffer
2. Run YOLO inference (blocking call — holds the event loop)
3. Parse results into `ai_data` dict via `_parse_results()`
4. **[NEW]** If saving enabled, enqueue `(frame.copy(), ai_data)` to save queue
5. JPEG encode, broadcast, repeat

A separate save worker thread drains the save queue and writes pairs to disk. The inference loop is never blocked by disk I/O — the enqueue is a lightweight in-memory handoff (frame copy + queue put) relative to inference time (~10–50ms per frame).

### Why pairing is guaranteed

`process_frames()` is single-threaded and sequential. The frame and `ai_data` enqueued together always belong to the same inference cycle — no frame tagging or tracking needed.

### Why frame.copy() is required

`np.frombuffer()` in the capture thread creates a view into the bytes object from `stdout.read()`. While each read produces a new bytes object, `frame.copy()` gives the save worker its own independent buffer that cannot be affected by anything the inference loop or capture thread does afterward.

---

## Implementation Plan

### 1. Add environment variable flag

In `app.py`, read flags at startup alongside existing env vars:

```python
SAVE_EVAL_FRAMES = os.getenv("SAVE_EVAL_FRAMES", "0") == "1"
SAVE_EVAL_PATH   = os.getenv("SAVE_EVAL_PATH", "/data/eval")
```

### 2. Add `import queue`

`threading` and `json` are already imported. Add `queue` to the import block:

```python
import queue
```

### 3. Add save queue and worker thread

Add to `VideoAIService.__init__`:

```python
self._save_queue: queue.Queue = queue.Queue() if SAVE_EVAL_FRAMES else None
self._save_thread = None
```

Add `_save_worker` method to `VideoAIService`:

```python
def _save_worker(self):
    os.makedirs(SAVE_EVAL_PATH, exist_ok=True)
    counter = 0
    while True:
        item = self._save_queue.get()
        if item is None:  # shutdown signal
            break
        frame, ai_data = item
        sample_id = f"{counter:06d}"
        jpeg = encode_jpeg(frame)
        with open(f"{SAVE_EVAL_PATH}/{sample_id}.jpg", "wb") as f:
            f.write(jpeg)
        with open(f"{SAVE_EVAL_PATH}/{sample_id}.json", "w") as f:
            json.dump(ai_data, f)
        counter += 1
```

**Note:** `encode_jpeg()` is used instead of `cv2.imwrite()`. `cv2` is only imported inside `__init__` to patch missing GUI methods and is not available in a worker thread. `encode_jpeg()` uses TurboJPEG/Pillow — the same path used for WebSocket transmission — and is available at module level.

### 4. Enqueue in inference loop

In `process_frames()`, after `ai_data = self._parse_results(results)`, add:

```python
if SAVE_EVAL_FRAMES:
    self._save_queue.put((frame.copy(), ai_data))
```

**Note:** Enqueue `ai_data` (the already-parsed dict), not the raw Ultralytics result object. `_parse_results()` already produces a JSON-serializable dict — no separate serialize step needed.

### 5. Start and stop the save thread

In `start()`:

```python
if SAVE_EVAL_FRAMES:
    self._save_thread = threading.Thread(
        target=self._save_worker, daemon=False, name="eval-save"
    )
    self._save_thread.start()
    logger.info(f"Eval saving enabled → {SAVE_EVAL_PATH}")
```

In `stop()`, flush the queue before shutdown:

```python
if self._save_thread is not None:
    self._save_queue.put(None)   # shutdown signal
    self._save_thread.join(timeout=30)
```

Using `daemon=False` and joining on stop ensures frames already enqueued are flushed to disk before the process exits.

### 6. Add environment variables to Kubernetes yaml

In `k8s/video-ai-service.yaml`, add to the env section of whichever slot(s) you want to evaluate:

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

Verify the PVC name before applying: `kubectl get pvc -n ed5ge-rise-default`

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

- Save worker uses an unbounded queue — suitable for short evaluation runs only
- Raw BGR frames are ~700KB each at 640x360; `encode_jpeg()` reduces this to ~30–50KB
- The frame copy + queue put adds negligible overhead relative to inference time (~10–50ms)
- Disable saving (`SAVE_EVAL_FRAMES=0`) for all official latency measurements
- Each slot should save to its own subdirectory under `/data/eval/` to avoid conflicts
- `daemon=False` on the save thread ensures the queue is fully flushed before process exit
