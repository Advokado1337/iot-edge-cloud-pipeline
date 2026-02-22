# TensorRT Optimization for Video-AI-Service

## What It Does

TensorRT is NVIDIA's inference optimizer. It takes a trained YOLO model (`.pt` file) and compiles it into an optimized execution plan (`.engine` file) specific to the GPU it runs on.

### Performance Gains

- **Layer fusion** — Merges patterns like `Conv → BatchNorm → ReLU` into a single GPU kernel instead of three
- **FP16 precision** — Converts 32-bit weights to 16-bit, using the GPU's tensor cores for nearly double throughput with negligible accuracy loss
- **Memory planning** — Pre-allocates all GPU memory, no allocation during inference
- **Kernel auto-tuning** — Benchmarks multiple implementations on the specific GPU and picks the fastest

**Expected improvement:** Inference drops from ~20-40ms (PyTorch) to ~8-15ms (TensorRT) on a 2080 Ti for a nano model. ~10-20ms saved per frame.

## Important Constraint

A `.engine` file is **compiled for a specific GPU architecture and TensorRT version**. An engine built on a 2080 Ti won't work on an A100, and vice versa. This means:

- You cannot pre-build a single engine file and use it everywhere
- If you change the GPU type (e.g., switch `nodeSelector` in the K8s YAML), the old engine is invalid

## Implementation: Auto-Export at Startup

The solution is to let `app.py` build the engine automatically on first launch and cache it per GPU type.

### Startup behavior

```
1. Check: does a .engine file exist for this GPU?
   - YES → load it (fast, ~2 seconds)
   - NO  → convert .pt to .engine (slow, ~2-3 minutes, happens once)
2. Start processing frames
```

### Code change in `app.py`

Replace the current model loading:

```python
self.model = YOLO(MODEL_PATH)
```

With:

```python
import torch

if MODEL_PATH.endswith('.pt'):
    # Build a cache filename that includes the GPU name
    gpu_name = torch.cuda.get_device_name(0).replace(' ', '_')
    cache_path = MODEL_PATH.replace('.pt', f'.{gpu_name}.engine')

    if os.path.exists(cache_path):
        logger.info(f"Loading cached TensorRT engine: {cache_path}")
        self.model = YOLO(cache_path)
    else:
        logger.info(f"Exporting TensorRT engine for {gpu_name} (first run, may take a few minutes)...")
        model = YOLO(MODEL_PATH)
        model.export(format='engine', half=True, imgsz=(FRAME_HEIGHT, FRAME_WIDTH))
        # Ultralytics saves the .engine next to the .pt file
        default_engine = MODEL_PATH.replace('.pt', '.engine')
        os.rename(default_engine, cache_path)
        self.model = YOLO(cache_path)
else:
    self.model = YOLO(MODEL_PATH)
```

### How the cache filename works

The GPU name is embedded in the filename:

```
yolo26n-pose.NVIDIA_GeForce_RTX_2080_Ti.engine   ← cached for 2080 Ti
yolo26n-pose.NVIDIA_A100.engine                   ← cached for A100
```

- Switch GPU type → cache miss → auto-exports a new engine
- Same GPU type → cache hit → loads instantly

### No changes needed elsewhere

- The K8s YAML stays the same (`MODEL_PATH` still points to `.pt`)
- The rest of `app.py` is unchanged — Ultralytics uses the same API for `.pt` and `.engine` models
- Result parsing, WebSocket broadcast, everything downstream works identically

## Optional: Persistent Storage

If the pod gets deleted (not just restarted), the cached `.engine` file is lost and it re-exports on next launch. To avoid this, mount a `PersistentVolumeClaim`:

```yaml
# In video-ai-service.yaml, add to the container spec:
volumeMounts:
  - name: model-cache
    mountPath: /app/cache

# And in the pod spec:
volumes:
  - name: model-cache
    persistentVolumeClaim:
      claimName: model-cache-pvc
```

Then adjust the cache path in `app.py` to use `/app/cache/`. This way engine files survive pod recreation.

For most use cases this is optional — a few extra minutes of startup once is acceptable.
