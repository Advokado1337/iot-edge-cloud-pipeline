# Video + AI Service

Consolidated video ingestion and AI inference service that eliminates HTTP overhead between separate video and AI services.

## Architecture

**Before (2 services):**

```
RTSP → Java Gateway → HTTP/REST → AI Service → JSON → Gateway → WebSocket
        (JPEG encode)              (JPEG decode)
        ~50ms                      ~180ms (includes HTTP overhead)
```

**After (1 service):**

```
RTSP → Video+AI Service → WebSocket
       (direct inference)
       ~80-100ms total
```

## Key Features

- **GStreamer Pipeline**: Proper video pipeline with leaky queues (always processes latest frame)
- **Single JPEG Encode**: Only for WebSocket output, not for AI
- **Direct Inference**: No HTTP round-trip, no double JPEG encode/decode
- **GPU Acceleration**: CUDA for inference, optional nvdec for video decode

## Configuration

Environment variables:

| Variable       | Default                          | Description                 |
| -------------- | -------------------------------- | --------------------------- |
| `RTSP_URL`     | `rtsp://iot-mediamtx:8554/drone` | RTSP stream URL             |
| `MODEL_PATH`   | `yolov5nu.pt`                    | YOLO model file             |
| `TARGET_FPS`   | `15`                             | Target frames per second    |
| `FRAME_WIDTH`  | `640`                            | Frame width                 |
| `FRAME_HEIGHT` | `360`                            | Frame height                |
| `JPEG_QUALITY` | `80`                             | JPEG quality (1-100)        |
| `WS_PORT`      | `8080`                           | WebSocket server port       |
| `LOG_INTERVAL` | `5`                              | Logging interval in seconds |
| `RTSP_LATENCY_MS` | `0`                          | `rtspsrc` latency in ms     |
| `GST_DECODER`  | (auto)                           | Override decoder element (e.g. `avdec_h264`) |
| `FORCE_OPENCV` | `0`                              | Force OpenCV capture backend |
| `USE_GST_OPENCV` | `0`                            | Use OpenCV GStreamer backend (`CAP_GSTREAMER`) |
| `OPENCV_GST_PIPELINE` | (auto)                     | Full pipeline override for OpenCV-GStreamer |
| `DEBUG_GST_ONLY` | `0`                            | Skip YOLO + WS, run capture-only |
| `GST_DEBUG_SAMPLE_ONLY` | `0`                      | Pull samples but skip buffer mapping |

### Important: OpenCV + GI/GStreamer

In this container environment, importing `cv2` and GI/GStreamer in the same process has been observed to crash with a native abort. The service avoids this by only importing one backend per process:

- **GI/GStreamer backend**: set `FORCE_OPENCV=0` (default). Ensure nothing else imports `cv2` (e.g. via other libraries).
- **OpenCV backend**: set `FORCE_OPENCV=1`. For low-latency RTSP, also set `USE_GST_OPENCV=1` and provide an `OPENCV_GST_PIPELINE` with `queue leaky=downstream` + `appsink drop=true`.

## Endpoints

- `ws://host:8080/ws/video` - WebSocket for video frames + AI results
- `http://host:8080/health` - Health check
- `http://host:8080/metrics` - Service metrics

## WebSocket Protocol

The service uses the same protocol as the original Java gateway for dashboard compatibility:

1. **Binary frame**: 8-byte timestamp header + JPEG bytes
2. **JSON message**: AI detection results

```javascript
// Binary frame handling
ws.onmessage = (event) => {
  if (event.data instanceof ArrayBuffer) {
    const jpegData = event.data.slice(8);
    // Display JPEG...
  } else {
    const aiResult = JSON.parse(event.data);
    // Handle AI detections...
  }
};
```

## Building

### GPU Version (Production)

```bash
# Build base image once (or whenever requirements/system deps change)
docker build -t registry.ice.ri.se/dtse-agvan-thesis/video-ai-base:gpu -f Dockerfile.gpu.base .
docker push registry.ice.ri.se/dtse-agvan-thesis/video-ai-base:gpu

# Fast rebuilds for app-only changes
docker build -t registry.ice.ri.se/dtse-agvan-thesis/video-ai-service:gpu -f Dockerfile.gpu .
docker push registry.ice.ri.se/dtse-agvan-thesis/video-ai-service:gpu
```

### CPU Version (Development)

```bash
docker build -t video-ai-service:cpu -f Dockerfile.cpu .
```

### GStreamer Probe (Debug Only)

Use this minimal image to validate RTSP + GStreamer in isolation (no YOLO, no OpenCV).

```bash
docker build -t registry.ice.ri.se/dtse-agvan-thesis/video-gst-test:latest -f Dockerfile.gsttest .
docker push registry.ice.ri.se/dtse-agvan-thesis/video-gst-test:latest
```

## Deployment

Apply the Kubernetes manifest:

```bash
kubectl apply -f k8s/video-ai-service.yaml
```

For the GStreamer probe:

```bash
kubectl apply -f k8s/video-gst-test.yaml
kubectl logs -n ed5ge-rise-default -l app=iot-video-gst-test -f
```

## Expected Performance Improvement

| Metric        | Before   | After  | Improvement   |
| ------------- | -------- | ------ | ------------- |
| HTTP overhead | ~30-50ms | 0ms    | Eliminated    |
| JPEG encode   | 2x       | 1x     | 50% reduction |
| Total latency | ~230ms   | ~100ms | ~57% faster   |
| FPS           | ~15      | ~20-25 | +33-67%       |

## Notes

- The service falls back to OpenCV if GStreamer is not available
- GPU decode (nvdec) requires proper NVIDIA drivers in container
- The Java Gateway is still needed for MQTT/sensor handling
