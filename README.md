# IoT Edge-to-Cloud Video Analytics Pipeline

A real-time video analytics pipeline built as part of a master's thesis at RISE Research Institutes of Sweden. The system streams video via RTSP, runs YOLO object detection either on the edge or in the cloud, and delivers annotated frames to a browser dashboard over WebSocket.

Three deployment scenarios are evaluated:

- **On-premise** — NVIDIA Jetson (local edge device)
- **Network edge** — Kubernetes cluster at the network edge
- **Cloud** — Kubernetes cluster in the cloud

## Architecture

```
Camera (USB/RTSP)
    │ RTSP/H.264
    ▼
MediaMTX  ──── relays stream to all consumers
    │
    └──▶ Video AI Slots (iot-vai-0 … iot-vai-3)
              │  GStreamer subprocess → YOLO → WebSocket
              ▼
         Nginx Dashboard  ──  proxies /ws/video/0..3 to each slot
              │
              ▼
         Browser (HTML5 Canvas, up to 4 panels)

Sensor path (separate):
Sensors → MQTT → Mosquitto → Java Gateway → WebSocket → Dashboard
```

## Components

| Component           | Description                                                                   |
| ------------------- | ----------------------------------------------------------------------------- |
| `video-ai-service/` | Python service — GStreamer frame capture, YOLO inference, WebSocket broadcast |
| `dashboard/`        | Static HTML/JS dashboard served by Nginx                                      |
| `src/`              | Java Spring Boot gateway — handles MQTT sensor data                           |
| `k8s/`              | Kubernetes manifests for all services                                         |
| `eval/`             | Evaluation scripts and experiment logs                                        |
| `sensor-simulator/` | MQTT sensor data simulator for testing                                        |
| `mediamtx/`         | MediaMTX RTSP relay configuration                                             |

## Latency Metrics

Two primary metrics used in the thesis evaluation:

- **G2G (Glass-to-Glass)** — total time from camera capture to frame rendered in browser
- **G2A (Glass-to-Algorithm)** — time from camera capture to inference completion

Per-frame timing is included in each WebSocket message: `pipeWaitMs`, `queueMs`, `inferenceMs`, `parseMs`, `encodeMs`, `broadcastMs`.

## Build & Deploy

Replace `<your-registry>` with your own container registry (e.g. `docker.io/username`, `ghcr.io/username`).

### Video AI Service

```bash
# GPU base image (build once, reuse across app rebuilds)
docker build -t <your-registry>/video-ai-base:gpu \
  -f video-ai-service/Dockerfile.gpu.base ./video-ai-service

# App image (GPU)
docker build -t <your-registry>/video-ai-service:gpu \
  -f video-ai-service/Dockerfile.gpu ./video-ai-service

# Jetson
docker build -t <your-registry>/video-ai-service:jetson \
  -f video-ai-service/Dockerfile.jetson ./video-ai-service

# CPU (local development, no GPU required)
docker build -t <your-registry>/video-ai-service:cpu \
  -f video-ai-service/Dockerfile.cpu ./video-ai-service
```

### Dashboard

```bash
docker build -t <your-registry>/dashboard:latest ./dashboard
```

### Java Gateway

```bash
./mvnw clean package
docker build -t <your-registry>/gateway:latest -f Dockerfile .
```

### Kubernetes

```bash
# Update image references in k8s/ manifests to match your registry, then:
kubectl apply -f k8s/
```

### Local (Docker Compose)

```bash
# Standard
docker-compose up -d

# Jetson
docker-compose -f docker-compose.jetson.yml up -d
```

## Key Environment Variables

| Variable             | Default                          | Description                              |
| -------------------- | -------------------------------- | ---------------------------------------- |
| `RTSP_URL`           | `rtsp://iot-mediamtx:8554/drone` | Stream source                            |
| `INSTANCE_ID`        | `0`                              | Slot number (0–3)                        |
| `MODEL_PATH`         | `yolov5nu.pt`                    | YOLO model file                          |
| `MODEL_CONF`         | `0.25`                           | Confidence threshold                     |
| `TARGET_FPS`         | `15`                             | Max inference rate                       |
| `FRAME_WIDTH/HEIGHT` | `640/360`                        | Resize before inference                  |
| `JPEG_QUALITY`       | `80`                             | WebSocket transmission quality           |
| `GST_DECODER`        | _(auto-probed)_                  | Force decoder: `nvh264dec`, `avdec_h264` |
