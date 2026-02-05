"""
Consolidated Video + AI Service
================================
Combines RTSP video ingestion and AI inference in a single service
to eliminate HTTP overhead and double JPEG encoding.

Uses GStreamer for proper video pipeline with leaky queues (latest frame only).
"""

import asyncio
import json
import struct
import time
import threading
import logging
from datetime import datetime
from typing import Dict, Set, Optional
import os

import cv2
import numpy as np

# Try to import GStreamer, fall back to OpenCV if not available
try:
    import gi
    gi.require_version('Gst', '1.0')
    gi.require_version('GstApp', '1.0')
    from gi.repository import Gst, GstApp, GLib
    GST_AVAILABLE = True
except ImportError:
    GST_AVAILABLE = False
    print("[WARN] GStreamer not available, falling back to OpenCV VideoCapture")

from aiohttp import web, WSMsgType

# Configuration from environment
RTSP_URL = os.environ.get('RTSP_URL', 'rtsp://iot-mediamtx:8554/drone')
MODEL_PATH = os.environ.get('MODEL_PATH', 'yolov5nu.pt')
TARGET_FPS = int(os.environ.get('TARGET_FPS', '15'))
FRAME_WIDTH = int(os.environ.get('FRAME_WIDTH', '640'))
FRAME_HEIGHT = int(os.environ.get('FRAME_HEIGHT', '360'))
JPEG_QUALITY = int(os.environ.get('JPEG_QUALITY', '80'))
WS_PORT = int(os.environ.get('WS_PORT', '8080'))
LOG_INTERVAL = int(os.environ.get('LOG_INTERVAL', '5'))  # Log every N seconds
FORCE_OPENCV = os.environ.get('FORCE_OPENCV', '').strip().lower() in ('1', 'true', 'yes')
GST_PIPELINE_OVERRIDE = os.environ.get('GST_PIPELINE', '').strip()
USE_GST_OPENCV = os.environ.get('USE_GST_OPENCV', '').strip().lower() in ('1', 'true', 'yes')
OPENCV_GST_PIPELINE = os.environ.get('OPENCV_GST_PIPELINE', '').strip()
OPENCV_GST_FORCE_URL = os.environ.get('OPENCV_GST_FORCE_URL', '').strip().lower() in ('1', 'true', 'yes')
DEBUG_GST_ONLY = os.environ.get('DEBUG_GST_ONLY', '').strip().lower() in ('1', 'true', 'yes')
GST_DEBUG_SAMPLE_ONLY = os.environ.get('GST_DEBUG_SAMPLE_ONLY', '').strip().lower() in ('1', 'true', 'yes')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


class VideoAIService:
    """
    Combined Video + AI service with proper GStreamer pipeline.
    
    Key features:
    - Leaky queue: Always processes latest frame, drops old ones
    - Single JPEG encode: Only for WebSocket output
    - Direct inference: No HTTP/REST overhead
    """
    
    def __init__(self):
        self.clients: Set[web.WebSocketResponse] = set()
        self.running = False
        self.frame_count = 0
        self.last_log_time = time.time()
        self.last_frame_time = 0
        self.fps = 0.0
        self.frame_times = []
        self.video_backend = "unknown"
        self.gst_decoder = None
        
        # Latest frame storage (thread-safe via GIL for simple assignment)
        self.latest_frame: Optional[np.ndarray] = None
        self.frame_lock = threading.Lock()
        
        # AI Model (skip in DEBUG_GST_ONLY to isolate capture issues)
        if DEBUG_GST_ONLY:
            self.model = None
            logger.info("DEBUG_GST_ONLY: skipping YOLO model load")
        else:
            from ultralytics import YOLO
            logger.info(f"Loading YOLO model: {MODEL_PATH}")
            self.model = YOLO(MODEL_PATH)
            
            # Try to use GPU if available
            try:
                self.model.to('cuda')
                logger.info("YOLO model loaded on GPU (CUDA)")
            except Exception as e:
                logger.warning(f"GPU not available, using CPU: {e}")
        
        # Video capture (initialized later)
        self.cap = None
        self.gst_pipeline = None
        self.gst_appsink = None
        self.gst_capture_thread = None
        self.gst_use_emit = False
        self.gst_logged_caps = False
        self.gst_sample_only = GST_DEBUG_SAMPLE_ONLY
        if self.gst_sample_only:
            logger.info("GST_DEBUG_SAMPLE_ONLY enabled: skipping buffer mapping and OpenCV resize in capture loop")
        self.opencv_backend_name = "OpenCV-FFmpeg"
        self.gst_inited = False
        self.opencv_has_gst = self._detect_opencv_gst()
        
    def _build_gstreamer_pipeline(self) -> str:
        """
        Build GStreamer pipeline string for stability.
        
        Key elements:
        - rtspsrc: RTSP source
        - videoconvert: Format conversion
        - appsink: Delivers frames to Python
        """
        # Allow full pipeline override for debugging
        if GST_PIPELINE_OVERRIDE:
            logger.info("Using GST_PIPELINE override")
            return GST_PIPELINE_OVERRIDE

        # Choose the best available H264 decoder from GStreamer
        decode_element = self._select_gst_decoder()

        # Stable, minimal pipeline (matches gst-launch test)
        pipeline = f'''
            rtspsrc location={RTSP_URL} latency=0 protocols=tcp !
            rtph264depay !
            h264parse !
            {decode_element} !
            videoconvert !
            video/x-raw,format=BGR !
            appsink name=sink emit-signals=false sync=false max-buffers=1 drop=true
        '''
        return pipeline

    def _ensure_gst_init(self):
        """Initialize GStreamer once before using ElementFactory or pipelines."""
        if GST_AVAILABLE and not self.gst_inited:
            Gst.init(None)
            self.gst_inited = True

    def _select_gst_decoder(self) -> str:
        """Pick the best available H264 decoder element."""
        if not GST_AVAILABLE:
            logger.warning("GStreamer GI not available, using avdec_h264")
            self.gst_decoder = "avdec_h264"
            return "avdec_h264"

        self._ensure_gst_init()

        # Order of preference: NVIDIA NVDEC, Intel VAAPI, software
        candidates = ("nvh264dec", "vaapih264dec", "avdec_h264")
        for element in candidates:
            try:
                if Gst.ElementFactory.find(element) is not None:
                    if element == "nvh264dec":
                        logger.info("Using NVIDIA hardware decode (nvh264dec)")
                    elif element == "vaapih264dec":
                        logger.info("Using Intel VAAPI decode (vaapih264dec)")
                    else:
                        logger.info("Using software decode (avdec_h264)")
                    self.gst_decoder = element
                    return element
            except Exception:
                # If GStreamer isn't fully initialized, fall back below
                continue

        logger.warning("No GStreamer H264 decoder found, falling back to avdec_h264")
        self.gst_decoder = "avdec_h264"
        return "avdec_h264"
    
    def _start_gstreamer(self) -> bool:
        """Initialize GStreamer pipeline."""
        if not GST_AVAILABLE:
            return False
            
        try:
            self._ensure_gst_init()
            pipeline_str = self._build_gstreamer_pipeline()
            logger.info(f"Starting GStreamer pipeline")
            
            self.gst_pipeline = Gst.parse_launch(pipeline_str)
            
            # Get appsink and configure
            appsink = self.gst_pipeline.get_by_name('sink')
            appsink.set_property('emit-signals', False)
            appsink.set_property('sync', False)
            appsink.set_property('max-buffers', 1)
            appsink.set_property('drop', True)
            self.gst_appsink = appsink
            self.gst_use_emit = not hasattr(appsink, "try_pull_sample")
            logger.info(f"AppSink has try_pull_sample: {hasattr(appsink, 'try_pull_sample')}")
            
            # Start pipeline
            self.gst_pipeline.set_state(Gst.State.PLAYING)
            
            # Wait for pipeline to start
            bus = self.gst_pipeline.get_bus()
            msg = bus.timed_pop_filtered(
                5 * Gst.SECOND,
                Gst.MessageType.STATE_CHANGED | Gst.MessageType.ERROR
            )
            
            if msg and msg.type == Gst.MessageType.ERROR:
                err, debug = msg.parse_error()
                logger.error(f"GStreamer error: {err.message}")
                return False
                
            logger.info("GStreamer pipeline started successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start GStreamer: {e}")
            return False
    
    def _on_gst_sample(self, appsink) -> Gst.FlowReturn:
        """GStreamer callback for new frame."""
        sample = appsink.emit('pull-sample')
        if sample is None:
            return Gst.FlowReturn.OK
            
        buffer = sample.get_buffer()
        caps = sample.get_caps()
        
        # Extract frame dimensions
        struct = caps.get_structure(0)
        width = struct.get_value('width')
        height = struct.get_value('height')
        
        # Map buffer to numpy array
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if success:
            frame = np.ndarray(
                (height, width, 3),
                buffer=map_info.data,
                dtype=np.uint8
            ).copy()  # Copy to release buffer
            buffer.unmap(map_info)
            
            with self.frame_lock:
                self.latest_frame = frame
                
        return Gst.FlowReturn.OK

    def _gst_capture_loop(self):
        """Pull-based GStreamer appsink loop to avoid callback thread issues."""
        if self.gst_appsink is None:
            logger.error("GStreamer appsink not initialized")
            return

        while self.running and self.gst_pipeline is not None:
            try:
                # Try to pull a sample with timeout (in nanoseconds)
                if self.gst_use_emit:
                    sample = self.gst_appsink.emit('try-pull-sample', 100 * Gst.MSECOND)
                else:
                    try:
                        sample = self.gst_appsink.try_pull_sample(100 * Gst.MSECOND)
                    except AttributeError:
                        logger.warning("AppSink try_pull_sample not available on instance; switching to emit")
                        self.gst_use_emit = True
                        sample = self.gst_appsink.emit('try-pull-sample', 100 * Gst.MSECOND)
                if sample is None:
                    continue

                buffer = sample.get_buffer()
                caps = sample.get_caps()
                if not self.gst_logged_caps:
                    try:
                        logger.info(f"GStreamer sample caps: {caps.to_string()}")
                    except Exception:
                        pass
                    self.gst_logged_caps = True

                # In sample-only debug mode, don't map buffers or use OpenCV
                if self.gst_sample_only:
                    with self.frame_lock:
                        self.latest_frame = True
                    continue

                # Extract frame dimensions
                struct = caps.get_structure(0)
                width = struct.get_value('width')
                height = struct.get_value('height')

                # Extract bytes and reshape (avoids map/unmap lifetime issues)
                data = buffer.extract_dup(0, buffer.get_size())
                frame = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))

                # Resize in Python to keep pipeline minimal/stable
                if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

                with self.frame_lock:
                    self.latest_frame = frame
            except Exception as e:
                logger.warning(f"GStreamer capture error: {e}")
                time.sleep(0.1)
    
    def _start_opencv(self) -> bool:
        """Fallback to OpenCV VideoCapture if GStreamer not available."""
        try:
            logger.info(f"Starting OpenCV capture: {RTSP_URL}")

            self.cap = self._open_opencv_capture()
            
            # Configure for low latency
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            if not self.cap.isOpened():
                logger.error("Failed to open RTSP stream with OpenCV")
                return False
                
            logger.info("OpenCV capture started successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start OpenCV: {e}")
            return False

    def _build_opencv_gst_pipeline(self) -> str:
        """Build GStreamer pipeline string for OpenCV capture."""
        decode_element = self._select_gst_decoder()

        pipeline = (
            f"rtspsrc location={RTSP_URL} latency=0 protocols=tcp ! "
            "rtph264depay ! h264parse ! "
            f"{decode_element} ! "
            "videoconvert ! "
            "video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false emit-signals=false"
        )
        return pipeline

    def _open_opencv_capture(self) -> cv2.VideoCapture:
        """Open OpenCV capture using either GStreamer or FFmpeg backend."""
        if USE_GST_OPENCV:
            if not self.opencv_has_gst:
                logger.warning("OpenCV was built without GStreamer support; falling back to FFmpeg")
            else:
                if OPENCV_GST_FORCE_URL:
                    logger.info("Using OpenCV GStreamer URL mode")
                    self.opencv_backend_name = "OpenCV-GStreamer(URL)"
                    return cv2.VideoCapture(RTSP_URL, cv2.CAP_GSTREAMER)

                pipeline = OPENCV_GST_PIPELINE or self._build_opencv_gst_pipeline()
                self.opencv_backend_name = "OpenCV-GStreamer(Pipeline)"
                logger.info(f"Using OpenCV GStreamer pipeline: {pipeline}")
                cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
                if cap.isOpened():
                    return cap

                logger.warning("OpenCV GStreamer pipeline failed to open; falling back to URL mode")
                cap.release()
                self.opencv_backend_name = "OpenCV-GStreamer(URL)"
                return cv2.VideoCapture(RTSP_URL, cv2.CAP_GSTREAMER)

        # FFmpeg backend with low-latency settings via environment
        self.opencv_backend_name = "OpenCV-FFmpeg"
        return cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

    def _detect_opencv_gst(self) -> bool:
        """Detect whether OpenCV is built with GStreamer support."""
        try:
            info = cv2.getBuildInformation()
            for line in info.splitlines():
                if "GStreamer" in line:
                    return "YES" in line
            return False
        except Exception:
            return False
    
    def _opencv_capture_loop(self):
        """Background thread for OpenCV capture (fallback mode)."""
        frame_interval = 1.0 / TARGET_FPS
        reconnect_delay = 5  # seconds between reconnection attempts
        
        while self.running:
            # If not connected, try to connect
            if self.cap is None or not self.cap.isOpened():
                logger.info(f"Connecting to RTSP stream: {RTSP_URL}")
                try:
                    if self.cap:
                        self.cap.release()
                    self.cap = self._open_opencv_capture()
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    
                    if self.cap.isOpened():
                        try:
                            backend = self.cap.getBackendName()
                            if backend:
                                self.opencv_backend_name = f"OpenCV-{backend}"
                                self.video_backend = self.opencv_backend_name
                                logger.info(f"OpenCV backend actual: {backend}")
                        except Exception:
                            pass
                        logger.info("RTSP stream connected successfully")
                    else:
                        logger.warning(f"RTSP stream not available, retrying in {reconnect_delay}s...")
                        time.sleep(reconnect_delay)
                        continue
                except Exception as e:
                    logger.warning(f"Failed to connect to RTSP: {e}, retrying in {reconnect_delay}s...")
                    time.sleep(reconnect_delay)
                    continue
            
            start = time.time()
            
            ret, frame = self.cap.read()
            if ret:
                # Resize if needed
                if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                
                with self.frame_lock:
                    self.latest_frame = frame
            else:
                # Lost connection, will reconnect on next iteration
                logger.warning("Lost RTSP connection, reconnecting...")
                self.cap.release()
                self.cap = None
                time.sleep(1)
                continue
            
            # Rate limiting
            elapsed = time.time() - start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    
    
    async def process_frames(self):
        """Main processing loop - runs inference and broadcasts results."""
        if DEBUG_GST_ONLY:
            logger.info("DEBUG_GST_ONLY enabled: skipping inference and websocket broadcast")
            await self._gst_debug_loop()
            return

        frame_interval = 1.0 / TARGET_FPS
        
        while self.running:
            loop_start = time.time()
            
            # Get latest frame
            with self.frame_lock:
                frame = self.latest_frame
                self.latest_frame = None  # Clear to detect stale frames
            
            if frame is None:
                await asyncio.sleep(0.01)
                continue
            
            # Run AI inference directly (no HTTP!)
            inference_start = time.time()
            results = self.model(frame, verbose=False)
            inference_ms = (time.time() - inference_start) * 1000
            
            # Extract detections
            detections = []
            detected_labels = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()
                    label_name = result.names[cls_id]
                    
                    detections.append({
                        "label": label_name,
                        "confidence": round(conf, 3),
                        "bbox": [round(b, 1) for b in xyxy]
                    })
                    detected_labels.append(label_name)
            
            # Encode JPEG (only once, for WebSocket output)
            encode_start = time.time()
            _, jpeg_buffer = cv2.imencode(
                '.jpg', 
                frame, 
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            jpeg_bytes = jpeg_buffer.tobytes()
            encode_ms = (time.time() - encode_start) * 1000
            
            # Build AI result JSON
            ai_result = {
                "type": "ai_result",
                "inferenceMs": round(inference_ms, 1),
                "aiResult": {
                    "detection": {
                        "objects_detected": list(set(detected_labels)),
                        "count": len(detections),
                        "detections": detections
                    }
                },
                "timestamp": datetime.now().isoformat()
            }
            
            # Broadcast to all WebSocket clients
            await self._broadcast(jpeg_bytes, ai_result)
            
            # Update metrics
            self.frame_count += 1
            now = time.time()
            self.frame_times.append(now)
            
            # Keep only last second of frame times for FPS calculation
            self.frame_times = [t for t in self.frame_times if now - t < 1.0]
            self.fps = len(self.frame_times)
            
            # Periodic logging
            if now - self.last_log_time >= LOG_INTERVAL:
                total_ms = (now - loop_start) * 1000
                logger.info(
                    f"FPS: {self.fps:.1f} | "
                    f"Inference: {inference_ms:.1f}ms | "
                    f"Encode: {encode_ms:.1f}ms | "
                    f"Total: {total_ms:.1f}ms | "
                    f"Clients: {len(self.clients)} | "
                    f"Detections: {detected_labels}"
                )
                self.last_log_time = now
            
            # Rate limiting
            elapsed = time.time() - loop_start
            if elapsed < frame_interval:
                await asyncio.sleep(frame_interval - elapsed)

    async def _gst_debug_loop(self):
        """Minimal loop for debugging GStreamer capture only."""
        frame_interval = 1.0 / TARGET_FPS
        while self.running:
            loop_start = time.time()
            with self.frame_lock:
                frame = self.latest_frame
                self.latest_frame = None
            if frame is None:
                await asyncio.sleep(0.05)
                continue
            self.frame_count += 1
            now = time.time()
            self.frame_times.append(now)
            self.frame_times = [t for t in self.frame_times if now - t < 1.0]
            self.fps = len(self.frame_times)
            if now - self.last_log_time >= LOG_INTERVAL:
                logger.info(f"[GST-DEBUG] FPS: {self.fps:.1f} | Frames: {self.frame_count}")
                self.last_log_time = now
            elapsed = time.time() - loop_start
            if elapsed < frame_interval:
                await asyncio.sleep(frame_interval - elapsed)
    
    async def _broadcast(self, jpeg_bytes: bytes, ai_result: dict):
        """Send frame and AI results to all connected WebSocket clients."""
        if not self.clients:
            return
        
        # Build binary frame with 8-byte header (matches existing dashboard format)
        timestamp_bytes = struct.pack('>Q', int(time.time() * 1000))
        frame_message = timestamp_bytes + jpeg_bytes
        
        # Send to all clients
        disconnected = set()

        # Iterate over a snapshot to avoid "set changed size during iteration"
        for client in list(self.clients):
            try:
                # Send binary frame
                await client.send_bytes(frame_message)
                # Send JSON AI result
                await client.send_str(json.dumps(ai_result))
            except Exception as e:
                logger.warning(f"Client disconnected: {e}")
                disconnected.add(client)
        
        # Remove disconnected clients
        if disconnected:
            self.clients -= disconnected
    
    async def websocket_handler(self, request: web.Request) -> web.WebSocketResponse:
        """Handle WebSocket connections from dashboard."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        client_ip = request.remote
        logger.info(f"WebSocket client connected: {client_ip}")
        
        # Send connection confirmation
        await ws.send_str(json.dumps({
            "type": "connected",
            "sessionId": f"video-ai-{int(time.time())}",
            "message": "Connected to Video+AI Service"
        }))
        
        self.clients.add(ws)
        
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    # Handle any client messages if needed
                    pass
                elif msg.type == WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {ws.exception()}")
        finally:
            self.clients.discard(ws)
            logger.info(f"WebSocket client disconnected: {client_ip}")
        
        return ws
    
    async def health_handler(self, request: web.Request) -> web.Response:
        """Health check endpoint."""
        # Always return healthy - video connection is optional
        video_connected = False
        if self.gst_pipeline is not None:
            video_connected = True
        elif self.cap is not None and self.cap.isOpened():
            video_connected = True
        return web.json_response({
            "status": "healthy",
            "service": "video-ai-service",
            "video_connected": video_connected,
            "fps": round(self.fps, 1),
            "clients": len(self.clients),
            "frames_processed": self.frame_count
        })
    
    async def metrics_handler(self, request: web.Request) -> web.Response:
        """Metrics endpoint for monitoring."""
        return web.json_response({
            "fps": round(self.fps, 1),
            "clients": len(self.clients),
            "frames_processed": self.frame_count,
            "uptime_seconds": int(time.time() - self.start_time),
            "model": MODEL_PATH,
            "rtsp_url": RTSP_URL,
            "video_backend": self.video_backend,
            "gst_decoder": self.gst_decoder
        })
    
    async def start(self):
        """Start the service."""
        self.running = True
        self.start_time = time.time()
        backend = "OpenCV"
        
        # Try GStreamer first, fall back to OpenCV capture loop
        if FORCE_OPENCV:
            logger.warning("FORCE_OPENCV enabled - skipping GStreamer")
            logger.info("Starting OpenCV capture thread (will retry until RTSP is available)...")
            capture_thread = threading.Thread(target=self._opencv_capture_loop, daemon=True)
            capture_thread.start()
            backend = self.opencv_backend_name
        elif GST_AVAILABLE:
            if not self._start_gstreamer():
                logger.warning("GStreamer failed, falling back to OpenCV")
                logger.info("Starting OpenCV capture thread (will retry until RTSP is available)...")
                capture_thread = threading.Thread(target=self._opencv_capture_loop, daemon=True)
                capture_thread.start()
                backend = self.opencv_backend_name
            else:
                backend = "GStreamer"
                self.gst_capture_thread = threading.Thread(target=self._gst_capture_loop, daemon=True)
                self.gst_capture_thread.start()
        else:
            logger.info("GStreamer not available, using OpenCV")
            logger.info("Starting OpenCV capture thread (will retry until RTSP is available)...")
            capture_thread = threading.Thread(target=self._opencv_capture_loop, daemon=True)
            capture_thread.start()
            backend = self.opencv_backend_name
        
        # Start frame processing (will wait for frames when they become available)
        asyncio.create_task(self.process_frames())
        
        self.video_backend = backend
        logger.info(f"Video capture backend: {backend}")
        logger.info("Service started - waiting for RTSP stream...")
    
    def stop(self):
        """Stop the service."""
        self.running = False
        
        if self.gst_pipeline:
            self.gst_pipeline.set_state(Gst.State.NULL)
        
        if self.cap:
            self.cap.release()


async def main():
    """Main entry point."""
    service = VideoAIService()
    
    # Create web application
    app = web.Application()
    if DEBUG_GST_ONLY:
        logger.info("DEBUG_GST_ONLY enabled: running capture-only mode (no YOLO, no /ws/video)")
    logger.info(f"OpenCV GStreamer support: {'yes' if service.opencv_has_gst else 'no'}")
    if not DEBUG_GST_ONLY:
        app.router.add_get('/ws/video', service.websocket_handler)
    app.router.add_get('/health', service.health_handler)
    app.router.add_get('/metrics', service.metrics_handler)
    
    # Start web server
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '0.0.0.0', WS_PORT)
    await site.start()
    
    logger.info(f"Video+AI Service started on port {WS_PORT}")
    if not DEBUG_GST_ONLY:
        logger.info(f"WebSocket endpoint: ws://0.0.0.0:{WS_PORT}/ws/video")
    logger.info(f"Health endpoint: http://0.0.0.0:{WS_PORT}/health")
    
    # Start video+AI processing after web server is live
    await service.start()
    
    # Keep running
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
