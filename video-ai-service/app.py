"""
Video + AI Service  —  Option 1 (GI/GStreamer + TurboJPEG, no OpenCV)
=====================================================================
Combines RTSP video ingestion and AI inference in a single service.

Key design choices
------------------
* **GStreamer (GI)** for RTSP capture — gives explicit control over
  buffering / latency via leaky queues and ``appsink drop=true``.
* **TurboJPEG** (with Pillow fallback) for JPEG encoding — fast and
  avoids pulling in OpenCV which crashes when mixed with GI/GStreamer
  in the same process.
* **Ultralytics YOLO** for inference — works on raw numpy arrays,
  does *not* require ``cv2`` at import time.
"""

from __future__ import annotations

import asyncio
import io
import json
import struct
import time
import threading
import traceback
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
# GStreamer (GI) — hard requirement for this build
# ---------------------------------------------------------------------------
import gi  # type: ignore
gi.require_version('Gst', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import Gst, GstApp, GLib  # type: ignore  # noqa: E402

Gst.init(None)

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
GST_PIPELINE    = os.environ.get('GST_PIPELINE', '').strip()
GST_DECODER     = os.environ.get('GST_DECODER', '').strip()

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
        logger.info(f"Using GST_DECODER override: {GST_DECODER}")
        return GST_DECODER

    for name in ("nvh264dec", "vaapih264dec", "avdec_h264"):
        if Gst.ElementFactory.find(name) is not None:
            logger.info(f"Selected H.264 decoder: {name}")
            return name

    logger.warning("No H.264 decoder found via ElementFactory — defaulting to avdec_h264")
    return "avdec_h264"


def _build_pipeline() -> tuple[str, str]:
    """Build the GStreamer pipeline string. Returns (pipeline_str, decoder_name)."""
    if GST_PIPELINE:
        logger.info("Using GST_PIPELINE env override")
        return GST_PIPELINE, "custom"

    decoder = _select_decoder()

    pipe = (
        f"rtspsrc location={RTSP_URL} latency={RTSP_LATENCY_MS} "
        f"protocols=tcp drop-on-latency=true do-retransmission=false ! "
        f"rtph264depay ! h264parse ! "
        f"{decoder} ! "
        f"videoconvert ! videoscale ! "
        f"video/x-raw,format=BGR,width={FRAME_WIDTH},height={FRAME_HEIGHT} ! "
        f"queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
        f"appsink name=sink emit-signals=false sync=false max-buffers=1 drop=true"
    )
    return pipe, decoder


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
    """GStreamer capture -> YOLO inference -> WebSocket broadcast."""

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

        # GStreamer objects (set during _start_pipeline)
        self._pipeline: Optional[Gst.Pipeline] = None
        self._appsink = None
        self._bus: Optional[Gst.Bus] = None
        self._gst_lock = threading.Lock()   # protects pipeline teardown vs pull
        self._cap_thread: Optional[threading.Thread] = None

        # AI model
        # Patch cv2 headless before ultralytics import — headless build has no
        # GUI functions (imshow/imwrite/waitKey) but ultralytics copies them at
        # import time.  Provide stubs so it doesn't crash.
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
    # GStreamer pipeline management
    # ------------------------------------------------------------------
    def _start_pipeline(self) -> bool:
        """Parse, configure & start the GStreamer pipeline."""
        try:
            pipeline_str, self.decoder_name = _build_pipeline()
            logger.info(f"Pipeline: {pipeline_str}")

            self._pipeline = Gst.parse_launch(pipeline_str)
            self._bus = self._pipeline.get_bus()

            self._appsink = self._pipeline.get_by_name('sink')
            if self._appsink is None:
                logger.error("appsink element not found in pipeline")
                self._stop_pipeline()
                return False

            # Ensure pull-mode settings
            self._appsink.set_property('emit-signals', False)
            self._appsink.set_property('sync', False)
            self._appsink.set_property('max-buffers', 1)
            self._appsink.set_property('drop', True)

            ret = self._pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                logger.error("Pipeline failed to enter PLAYING state")
                self._stop_pipeline()
                return False

            # Wait for preroll or error (10s timeout for RTSP negotiation)
            msg = self._bus.timed_pop_filtered(
                10 * Gst.SECOND,
                Gst.MessageType.ASYNC_DONE | Gst.MessageType.ERROR,
            )
            if msg is None:
                logger.info("Pipeline preroll timed out (10s) — stream may not be active yet, continuing anyway")
            elif msg.type == Gst.MessageType.ERROR:
                err, debug = msg.parse_error()
                logger.error(f"Pipeline error: {err.message}")
                if debug:
                    logger.debug(f"Pipeline debug: {debug}")
                self._stop_pipeline()
                return False
            else:
                logger.info("Pipeline preroll complete (ASYNC_DONE)")

            logger.info("GStreamer pipeline PLAYING — capture loop will now pull frames")
            return True

        except Exception as e:
            logger.error(f"_start_pipeline exception: {e}")
            traceback.print_exc()
            self._stop_pipeline()
            return False

    def _stop_pipeline(self):
        if self._pipeline is not None:
            try:
                self._pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass
        self._pipeline = None
        self._appsink = None
        self._bus = None

    # ------------------------------------------------------------------
    # Capture thread
    # ------------------------------------------------------------------
    def _capture_loop(self):
        """
        Pull frames from GStreamer appsink in a background thread.

        Handles reconnection: if the pipeline dies or the RTSP source
        disappears the loop tears it down, waits, and retries.
        """
        RECONNECT_DELAY = 5
        logged_caps = False

        while self.running:
            # ---- ensure pipeline is up ----
            if self._pipeline is None or self._appsink is None:
                logged_caps = False
                if not self._start_pipeline():
                    logger.info(f"Retrying pipeline in {RECONNECT_DELAY}s ...")
                    time.sleep(RECONNECT_DELAY)
                    continue

            # ---- check for async errors / EOS ----
            if self._bus is not None:
                msg = self._bus.timed_pop_filtered(
                    0,
                    Gst.MessageType.ERROR | Gst.MessageType.EOS,
                )
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        err, debug = msg.parse_error()
                        logger.error(f"Runtime error: {err.message}")
                        if debug:
                            logger.debug(debug)
                    else:
                        logger.warning("EOS received")
                    self._stop_pipeline()
                    time.sleep(1)
                    continue

            # ---- pull a sample ----
            try:
                with self._gst_lock:
                    if self._appsink is None:
                        break
                    sample = self._appsink.emit("try-pull-sample", 100 * Gst.MSECOND)
            except Exception as e:
                logger.warning(f"try-pull-sample error: {e}")
                time.sleep(0.1)
                continue

            if sample is None:
                if not hasattr(self, '_no_frame_logged'):
                    self._no_frame_logged = time.time()
                elif time.time() - self._no_frame_logged > 10:
                    logger.warning("No frames received from appsink for 10s — is the RTSP stream active?")
                    self._no_frame_logged = time.time()
                continue

            if not hasattr(self, '_first_frame_logged'):
                self._first_frame_logged = True
                logger.info("First frame received from GStreamer appsink")

            # ---- extract numpy frame ----
            try:
                buf = sample.get_buffer()
                caps = sample.get_caps()

                if not logged_caps:
                    logger.info(f"First sample caps: {caps.to_string()}")
                    logged_caps = True

                info = caps.get_structure(0)
                fmt = info.get_value('format')
                width = info.get_value('width')
                height = info.get_value('height')

                if fmt != 'BGR':
                    if not logged_caps:
                        logger.warning(f"Unexpected format from appsink: {fmt} (expected BGR) — caps={caps.to_string()}")
                    continue

                ok, map_info = buf.map(Gst.MapFlags.READ)
                if not ok:
                    continue

                expected = int(height) * int(width) * 3
                actual = map_info.size

                if actual == expected:
                    frame = np.ndarray(
                        (height, width, 3), dtype=np.uint8, buffer=map_info.data
                    ).copy()
                elif actual > expected:
                    # Stride padding — take only the valid columns
                    row_stride = actual // int(height)
                    stride_w = row_stride // 3
                    frame = (
                        np.ndarray((height, stride_w, 3), dtype=np.uint8, buffer=map_info.data)
                        [:, :width, :]
                        .copy()
                    )
                else:
                    buf.unmap(map_info)
                    logger.warning(f"Buffer too small: {actual} vs expected {expected}")
                    continue

                buf.unmap(map_info)

                with self.frame_lock:
                    self.latest_frame = frame

            except Exception as e:
                logger.warning(f"Frame extraction error: {e}")
                time.sleep(0.05)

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
            "video_connected": self._pipeline is not None,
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
            "video_backend": "GStreamer-Native",
            "gst_decoder": self.decoder_name,
        })

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def start(self):
        self.running = True
        self.start_time = time.time()

        # Capture runs in a non-daemon thread (joined on shutdown for clean teardown)
        self._cap_thread = threading.Thread(target=self._capture_loop, daemon=False, name="gst-capture")
        self._cap_thread.start()

        # Inference + broadcast runs on the asyncio event loop
        asyncio.create_task(self.process_frames())

        logger.info("Video backend: GStreamer-Native (no OpenCV)")
        logger.info("Service started — waiting for RTSP stream ...")

    def stop(self):
        self.running = False
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=3.0)
        with self._gst_lock:
            self._stop_pipeline()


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
