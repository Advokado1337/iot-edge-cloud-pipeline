"""
Video + AI Service  —  GStreamer subprocess + TurboJPEG + YOLO
==============================================================
Combines video ingestion and AI inference in a single service.

Key design choices
------------------
* **GStreamer subprocess** for video capture — ``gst-launch-1.0`` runs in
  a separate process and pipes raw BGR frames to stdout via ``fdsink``.
  This avoids the SIGABRT crash that occurs when GI/GStreamer Python
  bindings are called from a background thread in a process that also
  has torch/CUDA loaded.
* **TurboJPEG** (with Pillow fallback) for JPEG encoding.
* **Ultralytics YOLO** for inference on GPU (PyTorch or TensorRT engine).

Camera modes (CAMERA_MODE env var)
-----------------------------------
* ``rtsp``  — consume an RTSP stream via rtspsrc (cloud / network-edge)
* ``usb``   — capture directly from a USB camera via v4l2src (on-premise / Jetson)
"""

from __future__ import annotations

import asyncio
import io
import json
import queue
import struct
import time
import threading
import subprocess
import logging
from datetime import datetime
from typing import Set, Optional
import os

import numpy as np
from PIL import Image
from aiohttp import web, WSMsgType

# ---------------------------------------------------------------------------
# Optional fast JPEG encoder
# ---------------------------------------------------------------------------
try:
    from turbojpeg import TJPF_BGR, TurboJPEG  # type: ignore
    _TURBOJPEG = TurboJPEG()
    _TURBOJPEG_BGR = TJPF_BGR
except Exception:
    _TURBOJPEG = None
    _TURBOJPEG_BGR = None

# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------
CAMERA_MODE     = os.environ.get('CAMERA_MODE', 'rtsp').strip().lower()  # 'rtsp' or 'usb'
RTSP_URL        = os.environ.get('RTSP_URL', 'rtsp://iot-mediamtx:8554/drone')
USB_DEVICE      = os.environ.get('USB_DEVICE', '/dev/video0')
INSTANCE_ID     = os.environ.get('INSTANCE_ID', '0')
INSTANCE_LABEL  = os.environ.get('INSTANCE_LABEL', 'Video AI')
MODEL_PATH      = os.environ.get('MODEL_PATH', 'yolov5nu.pt')
MODEL_CONF      = float(os.environ.get('MODEL_CONF', '0.25'))
MODEL_MAX_DET   = int(os.environ.get('MODEL_MAX_DET', '20'))
YOLO_CLASSES    = os.environ.get('YOLO_CLASSES', '').strip()   # comma-separated, for YOLO-World
TARGET_FPS      = int(os.environ.get('TARGET_FPS', '15'))
FRAME_WIDTH     = int(os.environ.get('FRAME_WIDTH', '640'))
FRAME_HEIGHT    = int(os.environ.get('FRAME_HEIGHT', '360'))
JPEG_QUALITY    = int(os.environ.get('JPEG_QUALITY', '80'))
WS_PORT         = int(os.environ.get('WS_PORT', '8080'))
LOG_INTERVAL    = int(os.environ.get('LOG_INTERVAL', '5'))
RTSP_LATENCY_MS  = int(os.environ.get('RTSP_LATENCY_MS', '0'))
GST_DECODER      = os.environ.get('GST_DECODER', '').strip()
SAVE_EVAL_FRAMES      = os.getenv("SAVE_EVAL_FRAMES", "0") == "1"
SAVE_EVAL_PATH        = os.getenv("SAVE_EVAL_PATH", "/data/eval")
SAVE_EVAL_SAMPLE_RATE = int(os.getenv("SAVE_EVAL_SAMPLE_RATE", "1"))

FRAME_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 3  # BGR

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _select_decoder() -> str:
    """Return the best available GStreamer H.264 decoder element name."""
    if GST_DECODER:
        return GST_DECODER
    # Probe via gst-inspect — prefer Jetson hardware decoder first
    for name in ("nvv4l2decoder", "nvh264dec", "vaapih264dec", "avdec_h264"):
        try:
            ret = subprocess.run(
                ["gst-inspect-1.0", name],
                capture_output=True, timeout=5,
            )
            if ret.returncode == 0:
                logger.info(f"Selected H.264 decoder: {name}")
                return name
        except Exception:
            pass
    logger.warning("No H.264 decoder probed — defaulting to avdec_h264")
    return "avdec_h264"


def _build_gst_rtsp_command(decoder: str) -> list[str]:
    """Build a gst-launch-1.0 command that reads from an RTSP source."""
    return [
        "gst-launch-1.0", "-q", "-e",
        "rtspsrc",
            f"location={RTSP_URL}",
            f"latency={RTSP_LATENCY_MS}",
            "protocols=tcp",
            "drop-on-latency=true",
            "do-retransmission=false",
        "!", "rtph264depay",
        "!", "h264parse",
        "!", decoder,
        "!", "videoconvert",
        "!", "videoscale",
        "!", f"video/x-raw,format=BGR,width={FRAME_WIDTH},height={FRAME_HEIGHT}",
        "!", "queue",
            "leaky=downstream",
            "max-size-buffers=1",
            "max-size-bytes=0",
            "max-size-time=0",
        "!", "fdsink", "fd=1",
    ]


def _build_gst_usb_command() -> list[str]:
    """Build a gst-launch-1.0 command that reads from a USB camera via v4l2src.

    Requests MJPEG explicitly to avoid the USB bandwidth ceiling that YUYV hits
    at higher resolutions (e.g. YUYV 1280x720 is limited to 7.5fps by USB).
    MJPEG is compressed, so the camera delivers it at the full requested framerate.
    """
    return [
        "gst-launch-1.0", "-q", "-e",
        "v4l2src", f"device={USB_DEVICE}",
        "!", f"image/jpeg,width={FRAME_WIDTH},height={FRAME_HEIGHT},framerate={TARGET_FPS}/1",
        "!", "jpegdec",
        "!", "videoconvert",
        "!", f"video/x-raw,format=BGR,width={FRAME_WIDTH},height={FRAME_HEIGHT}",
        "!", "queue",
            "leaky=downstream",
            "max-size-buffers=1",
            "max-size-bytes=0",
            "max-size-time=0",
        "!", "fdsink", "fd=1",
    ]


def encode_jpeg(frame_bgr: np.ndarray) -> bytes:
    """Encode a BGR numpy array to JPEG bytes (no OpenCV needed)."""
    if _TURBOJPEG is not None:
        return _TURBOJPEG.encode(
            np.ascontiguousarray(frame_bgr),
            quality=JPEG_QUALITY,
            pixel_format=_TURBOJPEG_BGR,
        )

    # Pillow fallback (BGR -> RGB)
    rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
    img = Image.fromarray(rgb, mode='RGB')
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=JPEG_QUALITY, optimize=False)
    return buf.getvalue()


# ===================================================================
# Service
# ===================================================================
class VideoAIService:
    """GStreamer subprocess capture -> YOLO inference -> WS broadcast."""

    def __init__(self):
        # WebSocket clients
        self.clients: Set[web.WebSocketResponse] = set()

        # State
        self.running = False
        self.frame_count = 0
        self.fps = 0.0
        self.frame_times: list[float] = []
        self.last_log_time = time.time()
        self.start_time = time.time()
        self.decoder_name = "unknown"

        # Frame drop tracking
        self.frames_read = 0       # total frames received from GStreamer
        self.frames_processed = 0  # total frames that entered inference

        # Latest frame (protected by lock)
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_time: float = 0.0      # when frame was captured
        self.latest_pipe_wait_ms: float = 0.0     # how long the blocking pipe read took
        self.frame_lock = threading.Lock()

        # Zero-wait frame signaling (capture thread -> process loop)
        self._frame_event: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # GStreamer subprocess
        self._gst_proc: Optional[subprocess.Popen] = None
        self._cap_thread: Optional[threading.Thread] = None

        # Accuracy evaluation frame saving
        self._save_queue: Optional[queue.Queue] = queue.Queue() if SAVE_EVAL_FRAMES else None
        self._save_thread: Optional[threading.Thread] = None
        self._eval_cycle_counter: int = 0

        # AI model
        import cv2
        if not hasattr(cv2, 'imshow'):
            cv2.imshow = lambda *a, **kw: None
        if not hasattr(cv2, 'destroyAllWindows'):
            cv2.destroyAllWindows = lambda *a, **kw: None
        if not hasattr(cv2, 'waitKey'):
            cv2.waitKey = lambda *a, **kw: 0

        logger.info(f"Loading YOLO model: {MODEL_PATH}")
        from ultralytics import YOLO
        self.model = YOLO(MODEL_PATH)
        try:
            self.model.to('cuda')
            logger.info("YOLO running on GPU (CUDA)")
        except Exception as e:
            logger.warning(f"GPU not available, using CPU: {e}")

        # Detect task from model metadata
        self.model_task = self._detect_task()
        logger.info(f"Model task: {self.model_task}")

        # YOLO-World: apply custom class prompts
        if YOLO_CLASSES and hasattr(self.model, 'set_classes'):
            classes = [c.strip() for c in YOLO_CLASSES.split(',') if c.strip()]
            self.model.set_classes(classes)
            logger.info(f"YOLO-World classes set: {classes}")

    def _detect_task(self) -> str:
        """Detect the model's task type from its filename or metadata."""
        # Ultralytics stores task in model.task for most models
        task = getattr(self.model, 'task', None)
        if task:
            return task  # 'detect', 'segment', 'pose', 'classify', 'obb'
        # Fallback: guess from filename
        name = MODEL_PATH.lower()
        if '-seg' in name:
            return 'segment'
        if '-pose' in name:
            return 'pose'
        if '-cls' in name:
            return 'classify'
        if '-obb' in name:
            return 'obb'
        if 'world' in name:
            return 'detect'  # YOLO-World is a detector
        return 'detect'

    # ------------------------------------------------------------------
    # Accuracy evaluation save worker
    # ------------------------------------------------------------------
    def _save_worker(self):
        os.makedirs(SAVE_EVAL_PATH, exist_ok=True)
        logger.info(f"Eval save worker started → {SAVE_EVAL_PATH}")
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
        logger.info(f"Eval save worker stopped — {counter} pairs saved to {SAVE_EVAL_PATH}")

    # ------------------------------------------------------------------
    # GStreamer subprocess management
    # ------------------------------------------------------------------
    def _start_gst(self) -> bool:
        """Launch gst-launch-1.0 subprocess piping raw BGR to stdout."""
        try:
            if CAMERA_MODE == 'usb':
                cmd = _build_gst_usb_command()
                self.decoder_name = "v4l2src"
            else:
                self.decoder_name = _select_decoder()
                cmd = _build_gst_rtsp_command(self.decoder_name)

            logger.info(f"Camera mode: {CAMERA_MODE}")
            logger.info(f"GStreamer command: {' '.join(cmd)}")

            self._gst_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=FRAME_BYTES * 2,
            )
            logger.info(f"GStreamer subprocess started (pid={self._gst_proc.pid})")
            return True

        except Exception as e:
            logger.error(f"Failed to start GStreamer subprocess: {e}")
            self._stop_gst()
            return False

    def _stop_gst(self):
        """Kill the GStreamer subprocess if running."""
        if self._gst_proc is not None:
            try:
                self._gst_proc.kill()
                self._gst_proc.wait(timeout=3)
            except Exception:
                pass
            # Log any stderr output
            try:
                stderr = self._gst_proc.stderr.read()
                if stderr:
                    logger.warning(f"GStreamer stderr: {stderr.decode(errors='replace')[-500:]}")
            except Exception:
                pass
        self._gst_proc = None

    # ------------------------------------------------------------------
    # Capture thread
    # ------------------------------------------------------------------
    def _capture_loop(self):
        """
        Read raw BGR frames from gst-launch-1.0 stdout in a background thread.
        Handles reconnection if the subprocess dies.
        """
        RECONNECT_DELAY = 5

        while self.running:
            # ---- ensure subprocess is up ----
            if self._gst_proc is None:
                if not self._start_gst():
                    logger.info(f"Retrying GStreamer in {RECONNECT_DELAY}s ...")
                    time.sleep(RECONNECT_DELAY)
                    continue

            # ---- read one frame (blocking, but in a thread) ----
            try:
                t_read_start = time.time()
                data = self._gst_proc.stdout.read(FRAME_BYTES)
                pipe_wait_ms = (time.time() - t_read_start) * 1000
            except Exception as e:
                logger.warning(f"stdout read error: {e}")
                self._stop_gst()
                time.sleep(1)
                continue

            if not data or len(data) < FRAME_BYTES:
                # Subprocess died or stream ended
                rc = self._gst_proc.poll()
                if rc is not None:
                    logger.warning(f"GStreamer subprocess exited (code={rc}) — reconnecting ...")
                else:
                    logger.warning("Incomplete frame read — reconnecting ...")
                self._stop_gst()
                time.sleep(RECONNECT_DELAY)
                continue

            # ---- first frame log ----
            if not hasattr(self, '_first_frame_logged'):
                self._first_frame_logged = True
                logger.info(
                    f"First frame received ({FRAME_WIDTH}x{FRAME_HEIGHT} BGR, "
                    f"{len(data)} bytes)"
                )

            # ---- convert to numpy ----
            frame = np.frombuffer(data, dtype=np.uint8).reshape(
                FRAME_HEIGHT, FRAME_WIDTH, 3
            )

            self.frames_read += 1

            with self.frame_lock:
                self.latest_frame = frame
                self.latest_frame_time = time.time()
                self.latest_pipe_wait_ms = pipe_wait_ms

            # Wake the process loop instantly (thread-safe)
            if self._loop and self._frame_event:
                self._loop.call_soon_threadsafe(self._frame_event.set)

        # Clean up on exit
        self._stop_gst()
        logger.info("Capture loop exiting")

    # ------------------------------------------------------------------
    # Inference + broadcast (async, runs on event-loop)
    # ------------------------------------------------------------------
    async def process_frames(self):
        """Pull latest frame, run YOLO, broadcast to WS clients."""
        frame_interval = 1.0 / TARGET_FPS

        while self.running:
            loop_start = time.time()

            with self.frame_lock:
                frame = self.latest_frame
                frame_time = self.latest_frame_time
                pipe_wait_ms = self.latest_pipe_wait_ms
                self.latest_frame = None

            if frame is None:
                self._frame_event.clear()
                try:
                    await asyncio.wait_for(self._frame_event.wait(), timeout=0.1)
                except asyncio.TimeoutError:
                    pass
                continue

            self.frames_processed += 1

            # ---- queue age: time frame sat waiting for inference ----
            queue_ms = (loop_start - frame_time) * 1000 if frame_time else 0.0

            # ---- inference ----
            t0 = time.time()
            results = self.model(frame, verbose=False, conf=MODEL_CONF, max_det=MODEL_MAX_DET)
            inference_ms = (time.time() - t0) * 1000

            # ---- parse results ----
            t1 = time.time()
            ai_data = self._parse_results(results)
            parse_ms = (time.time() - t1) * 1000

            if SAVE_EVAL_FRAMES:
                if self._eval_cycle_counter % SAVE_EVAL_SAMPLE_RATE == 0:
                    self._save_queue.put((frame.copy(), ai_data))
                self._eval_cycle_counter += 1

            # ---- JPEG encode ----
            t2 = time.time()
            jpeg_bytes = encode_jpeg(frame)
            encode_ms = (time.time() - t2) * 1000

            # ---- total processing (before broadcast) ----
            process_ms = (time.time() - loop_start) * 1000

            # ---- absolute timestamps (epoch ms) for end-to-end analysis ----
            capture_ts_ms = round(frame_time * 1000, 1) if frame_time else 0.0
            send_ts_ms = round(time.time() * 1000, 1)

            # ---- build timing breakdown ----
            timing = {
                "pipeWaitMs":  round(pipe_wait_ms, 1),
                "queueMs":     round(queue_ms, 1),
                "inferenceMs": round(inference_ms, 1),
                "parseMs":     round(parse_ms, 2),
                "encodeMs":    round(encode_ms, 1),
                "processMs":   round(process_ms, 1),
                "captureTsMs": capture_ts_ms,
                "sendTsMs":    send_ts_ms,
                # broadcastMs added after broadcast
            }

            # ---- build JSON payload ----
            ai_result = {
                "type": "ai_result",
                "instanceId": INSTANCE_ID,
                "instanceLabel": INSTANCE_LABEL,
                "task": self.model_task,
                "modelPath": MODEL_PATH,
                "inferenceMs": round(inference_ms, 1),
                "frameWidth": FRAME_WIDTH,
                "frameHeight": FRAME_HEIGHT,
                "aiResult": ai_data,
                "timing": timing,
                "timestamp": datetime.now().isoformat(),
            }

            # ---- broadcast ----
            t3 = time.time()
            await self._broadcast(jpeg_bytes, ai_result)
            broadcast_ms = (time.time() - t3) * 1000
            timing["broadcastMs"] = round(broadcast_ms, 1)

            total_ms = (time.time() - loop_start) * 1000
            timing["totalMs"] = round(total_ms, 1)

            # ---- metrics ----
            self.frame_count += 1
            now = time.time()
            self.frame_times.append(now)
            self.frame_times = [t for t in self.frame_times if now - t < 1.0]
            self.fps = len(self.frame_times)

            if now - self.last_log_time >= LOG_INTERVAL:
                dropped = self.frames_read - self.frames_processed
                drop_pct = (dropped / max(self.frames_read, 1)) * 100
                summary = self._log_summary(ai_data)
                logger.info(
                    f"FPS: {self.fps:.1f} | "
                    f"PipeWait: {pipe_wait_ms:.1f}ms | "
                    f"Queue: {queue_ms:.1f}ms | "
                    f"Inference: {inference_ms:.1f}ms | "
                    f"Parse: {parse_ms:.2f}ms | "
                    f"Encode: {encode_ms:.1f}ms | "
                    f"Broadcast: {broadcast_ms:.1f}ms | "
                    f"Total: {total_ms:.1f}ms | "
                    f"Dropped: {dropped}/{self.frames_read} ({drop_pct:.1f}%) | "
                    f"Clients: {len(self.clients)} | "
                    f"Task: {self.model_task} | "
                    f"{summary}"
                )
                self.last_log_time = now

            elapsed = time.time() - loop_start
            if elapsed < frame_interval:
                await asyncio.sleep(frame_interval - elapsed)

    # ------------------------------------------------------------------
    # Result parsing — handles all Ultralytics YOLO task types
    # ------------------------------------------------------------------
    def _parse_results(self, results) -> dict:
        """Parse Ultralytics results into a standardized dict.

        Returns a dict with keys depending on the task:
          detect/obb : {"detections": [...], "count": N, "labels": [...]}
          segment    : {"detections": [...], "count": N, "labels": [...]}
                       each detection also has "mask" (polygon points)
          pose       : {"detections": [...], "count": N, "labels": [...]}
                       each detection also has "keypoints" [...]
          classify   : {"classifications": [{label, confidence},...]}
        """
        data: dict = {}
        if not results:
            return data

        result = results[0]  # single-frame inference
        names = result.names or {}

        # ---- DETECTION (incl. YOLO-World) ----
        if self.model_task in ('detect',) and result.boxes is not None and len(result.boxes):
            detections = []
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                detections.append({
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": round(conf, 3),
                    "bbox": [round(c, 1) for c in xyxy],
                })
            labels = list({d["label"] for d in detections})
            data = {"detections": detections, "count": len(detections), "labels": labels}

        # ---- SEGMENTATION ----
        elif self.model_task == 'segment':
            detections = []
            masks_xy = result.masks.xy if result.masks is not None else []
            boxes = result.boxes if result.boxes is not None else []
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                det: dict = {
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": round(conf, 3),
                    "bbox": [round(c, 1) for c in xyxy],
                }
                # Add mask polygon if available
                if i < len(masks_xy):
                    poly = masks_xy[i]
                    # Downsample polygon to max 50 points for WS bandwidth
                    pts = poly.tolist() if hasattr(poly, 'tolist') else list(poly)
                    if len(pts) > 50:
                        step = max(1, len(pts) // 50)
                        pts = pts[::step]
                    det["mask"] = [[round(p[0], 1), round(p[1], 1)] for p in pts]
                detections.append(det)
            labels = list({d["label"] for d in detections})
            data = {"detections": detections, "count": len(detections), "labels": labels}

        # ---- POSE ----
        elif self.model_task == 'pose':
            detections = []
            kpts = result.keypoints  # Keypoints object
            boxes = result.boxes if result.boxes is not None else []
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                det: dict = {
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": round(conf, 3),
                    "bbox": [round(c, 1) for c in xyxy],
                }
                if kpts is not None and i < len(kpts.data):
                    # kpts.data[i] shape: [17, 3] for COCO (x, y, conf)
                    kp = kpts.data[i].tolist()
                    det["keypoints"] = [
                        [round(p[0], 1), round(p[1], 1), round(p[2], 3)]
                        for p in kp
                    ]
                detections.append(det)
            labels = list({d["label"] for d in detections})
            data = {"detections": detections, "count": len(detections), "labels": labels}

        # ---- CLASSIFICATION ----
        elif self.model_task == 'classify':
            probs = result.probs
            if probs is not None:
                top5_idx = probs.top5
                top5_conf = probs.top5conf.tolist()
                classifications = []
                for idx, conf in zip(top5_idx, top5_conf):
                    classifications.append({
                        "label": names.get(idx, str(idx)),
                        "confidence": round(conf, 3),
                    })
                data = {"classifications": classifications}

        # ---- OBB (Oriented Bounding Boxes) ----
        elif self.model_task == 'obb' and result.obb is not None and len(result.obb):
            detections = []
            for obb in result.obb:
                cls_id = int(obb.cls[0])
                conf = float(obb.conf[0])
                # obb.xyxyxyxy gives 4 corner points [4, 2]
                corners = obb.xyxyxyxy[0].tolist()
                detections.append({
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": round(conf, 3),
                    "corners": [[round(c[0], 1), round(c[1], 1)] for c in corners],
                })
            labels = list({d["label"] for d in detections})
            data = {"detections": detections, "count": len(detections), "labels": labels}

        return data

    def _log_summary(self, ai_data: dict) -> str:
        """Generate a concise log string from parsed AI results."""
        if "classifications" in ai_data:
            top = ai_data["classifications"][:3]
            return "Classes: " + ", ".join(f"{c['label']}({c['confidence']:.0%})" for c in top)
        labels = ai_data.get("labels", [])
        count = ai_data.get("count", 0)
        return f"Detections({count}): {labels}"

    # ------------------------------------------------------------------
    # WebSocket broadcast
    # ------------------------------------------------------------------
    async def _broadcast(self, jpeg_bytes: bytes, ai_result: dict):
        if not self.clients:
            return

        ts = struct.pack('>Q', int(time.time() * 1000))
        frame_msg = ts + jpeg_bytes
        payload = json.dumps(ai_result)

        gone: Set[web.WebSocketResponse] = set()
        for ws in list(self.clients):
            try:
                await ws.send_bytes(frame_msg)
                await ws.send_str(payload)
            except Exception:
                gone.add(ws)
        if gone:
            self.clients -= gone

    # ------------------------------------------------------------------
    # HTTP / WebSocket handlers
    # ------------------------------------------------------------------
    async def websocket_handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        logger.info(f"WS client connected: {request.remote}")
        await ws.send_str(json.dumps({
            "type": "connected",
            "sessionId": f"video-ai-{INSTANCE_ID}-{int(time.time())}",
            "instanceId": INSTANCE_ID,
            "instanceLabel": INSTANCE_LABEL,
            "task": self.model_task,
            "modelPath": MODEL_PATH,
            "message": "Connected to Video+AI Service",
        }))
        self.clients.add(ws)

        try:
            async for msg in ws:
                if msg.type == WSMsgType.ERROR:
                    logger.error(f"WS error: {ws.exception()}")
        finally:
            self.clients.discard(ws)
            logger.info(f"WS client disconnected: {request.remote}")
        return ws

    async def health_handler(self, request: web.Request) -> web.Response:
        return web.json_response({
            "status": "healthy",
            "service": "video-ai-service",
            "instanceId": INSTANCE_ID,
            "instanceLabel": INSTANCE_LABEL,
            "camera_mode": CAMERA_MODE,
            "video_connected": (
                self._gst_proc is not None and self._gst_proc.poll() is None
            ),
            "fps": round(self.fps, 1),
            "clients": len(self.clients),
            "frames_processed": self.frame_count,
        })

    async def metrics_handler(self, request: web.Request) -> web.Response:
        return web.json_response({
            "instanceId": INSTANCE_ID,
            "instanceLabel": INSTANCE_LABEL,
            "fps": round(self.fps, 1),
            "clients": len(self.clients),
            "frames_processed": self.frame_count,
            "uptime_seconds": int(time.time() - self.start_time),
            "model": MODEL_PATH,
            "camera_mode": CAMERA_MODE,
            "rtsp_url": RTSP_URL if CAMERA_MODE == 'rtsp' else None,
            "usb_device": USB_DEVICE if CAMERA_MODE == 'usb' else None,
            "video_backend": "GStreamer-subprocess",
            "gst_decoder": self.decoder_name,
        })

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def start(self):
        self.running = True
        self.start_time = time.time()
        self._loop = asyncio.get_running_loop()
        self._frame_event = asyncio.Event()

        # Capture runs in a background thread (reads from subprocess stdout)
        self._cap_thread = threading.Thread(
            target=self._capture_loop, daemon=False, name="gst-capture"
        )
        self._cap_thread.start()

        if SAVE_EVAL_FRAMES:
            self._save_thread = threading.Thread(
                target=self._save_worker, daemon=False, name="eval-save"
            )
            self._save_thread.start()

        # Inference + broadcast runs on the asyncio event loop
        asyncio.create_task(self.process_frames())

        logger.info("Video backend: GStreamer-subprocess (no GI in-process)")
        logger.info(f"Service started — camera mode: {CAMERA_MODE}")

    def stop(self):
        self.running = False
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=5.0)
        self._stop_gst()
        if self._save_thread is not None:
            self._save_queue.put(None)
            self._save_thread.join(timeout=30)


# ===================================================================
# Entry point
# ===================================================================
async def main():
    service = VideoAIService()

    app = web.Application()
    app.router.add_get('/ws/video', service.websocket_handler)
    app.router.add_get('/health', service.health_handler)
    app.router.add_get('/metrics', service.metrics_handler)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '0.0.0.0', WS_PORT)
    await site.start()

    logger.info(f"Listening on port {WS_PORT}")
    logger.info(f"  WS:      ws://0.0.0.0:{WS_PORT}/ws/video")
    logger.info(f"  Health:  http://0.0.0.0:{WS_PORT}/health")

    await service.start()

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        service.stop()
        await runner.cleanup()


if __name__ == '__main__':
    asyncio.run(main())
