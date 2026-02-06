"""
Video + AI Service  —  GStreamer subprocess + TurboJPEG + YOLO
==============================================================
Combines RTSP video ingestion and AI inference in a single service.

Key design choices
------------------
* **GStreamer subprocess** for RTSP capture — ``gst-launch-1.0`` runs in
  a separate process and pipes raw BGR frames to stdout via ``fdsink``.
  This avoids the SIGABRT crash that occurs when GI/GStreamer Python
  bindings are called from a background thread in a process that also
  has torch/CUDA loaded.
* **TurboJPEG** (with Pillow fallback) for JPEG encoding.
* **Ultralytics YOLO** for inference on GPU.
"""

from __future__ import annotations

import asyncio
import io
import json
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
RTSP_URL        = os.environ.get('RTSP_URL', 'rtsp://iot-mediamtx:8554/drone')
MODEL_PATH      = os.environ.get('MODEL_PATH', 'yolov5nu.pt')
TARGET_FPS      = int(os.environ.get('TARGET_FPS', '15'))
FRAME_WIDTH     = int(os.environ.get('FRAME_WIDTH', '640'))
FRAME_HEIGHT    = int(os.environ.get('FRAME_HEIGHT', '360'))
JPEG_QUALITY    = int(os.environ.get('JPEG_QUALITY', '80'))
WS_PORT         = int(os.environ.get('WS_PORT', '8080'))
LOG_INTERVAL    = int(os.environ.get('LOG_INTERVAL', '5'))
RTSP_LATENCY_MS = int(os.environ.get('RTSP_LATENCY_MS', '0'))
GST_DECODER     = os.environ.get('GST_DECODER', '').strip()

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
    # Probe via gst-inspect (fast, no GI needed in-process)
    for name in ("nvh264dec", "vaapih264dec", "avdec_h264"):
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


def _build_gst_command(decoder: str) -> list[str]:
    """Build a gst-launch-1.0 command that outputs raw BGR to stdout."""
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

        # Latest frame (protected by lock)
        self.latest_frame: Optional[np.ndarray] = None
        self.frame_lock = threading.Lock()

        # GStreamer subprocess
        self._gst_proc: Optional[subprocess.Popen] = None
        self._cap_thread: Optional[threading.Thread] = None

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

    # ------------------------------------------------------------------
    # GStreamer subprocess management
    # ------------------------------------------------------------------
    def _start_gst(self) -> bool:
        """Launch gst-launch-1.0 subprocess piping raw BGR to stdout."""
        try:
            self.decoder_name = _select_decoder()
            cmd = _build_gst_command(self.decoder_name)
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
                data = self._gst_proc.stdout.read(FRAME_BYTES)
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

            with self.frame_lock:
                self.latest_frame = frame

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
                self.latest_frame = None

            if frame is None:
                await asyncio.sleep(0.01)
                continue

            # ---- inference ----
            t0 = time.time()
            results = self.model(frame, verbose=False)
            inference_ms = (time.time() - t0) * 1000

            detections = []
            labels: list[str] = []
            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()
                    name = result.names[cls_id]
                    detections.append({
                        "label": name,
                        "confidence": round(conf, 3),
                        "bbox": [round(c, 1) for c in xyxy],
                    })
                    labels.append(name)

            # ---- JPEG encode ----
            t1 = time.time()
            jpeg_bytes = encode_jpeg(frame)
            encode_ms = (time.time() - t1) * 1000

            # ---- build JSON payload ----
            ai_result = {
                "type": "ai_result",
                "inferenceMs": round(inference_ms, 1),
                "aiResult": {
                    "detection": {
                        "objects_detected": list(set(labels)),
                        "count": len(detections),
                        "detections": detections,
                    }
                },
                "timestamp": datetime.now().isoformat(),
            }

            await self._broadcast(jpeg_bytes, ai_result)

            # ---- metrics ----
            self.frame_count += 1
            now = time.time()
            self.frame_times.append(now)
            self.frame_times = [t for t in self.frame_times if now - t < 1.0]
            self.fps = len(self.frame_times)

            if now - self.last_log_time >= LOG_INTERVAL:
                total_ms = (now - loop_start) * 1000
                logger.info(
                    f"FPS: {self.fps:.1f} | "
                    f"Inference: {inference_ms:.1f}ms | "
                    f"Encode: {encode_ms:.1f}ms | "
                    f"Total: {total_ms:.1f}ms | "
                    f"Clients: {len(self.clients)} | "
                    f"Detections: {labels}"
                )
                self.last_log_time = now

            elapsed = time.time() - loop_start
            if elapsed < frame_interval:
                await asyncio.sleep(frame_interval - elapsed)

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
            "sessionId": f"video-ai-{int(time.time())}",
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
            "video_connected": (
                self._gst_proc is not None and self._gst_proc.poll() is None
            ),
            "fps": round(self.fps, 1),
            "clients": len(self.clients),
            "frames_processed": self.frame_count,
        })

    async def metrics_handler(self, request: web.Request) -> web.Response:
        return web.json_response({
            "fps": round(self.fps, 1),
            "clients": len(self.clients),
            "frames_processed": self.frame_count,
            "uptime_seconds": int(time.time() - self.start_time),
            "model": MODEL_PATH,
            "rtsp_url": RTSP_URL,
            "video_backend": "GStreamer-subprocess",
            "gst_decoder": self.decoder_name,
        })

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def start(self):
        self.running = True
        self.start_time = time.time()

        # Capture runs in a background thread (reads from subprocess stdout)
        self._cap_thread = threading.Thread(
            target=self._capture_loop, daemon=False, name="gst-capture"
        )
        self._cap_thread.start()

        # Inference + broadcast runs on the asyncio event loop
        asyncio.create_task(self.process_frames())

        logger.info("Video backend: GStreamer-subprocess (no GI in-process)")
        logger.info("Service started — waiting for RTSP stream ...")

    def stop(self):
        self.running = False
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=5.0)
        self._stop_gst()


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
