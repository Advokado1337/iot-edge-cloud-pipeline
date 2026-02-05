import os
import time
import logging

try:
    import gi
    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    from gi.repository import Gst, GstApp
    GST_AVAILABLE = True
except Exception as exc:
    GST_AVAILABLE = False
    print(f"[ERROR] GStreamer GI not available: {exc}")


RTSP_URL = os.environ.get("RTSP_URL", "rtsp://iot-mediamtx:8554/drone")
FRAME_WIDTH = int(os.environ.get("FRAME_WIDTH", "640"))
FRAME_HEIGHT = int(os.environ.get("FRAME_HEIGHT", "360"))
LOG_INTERVAL = int(os.environ.get("LOG_INTERVAL", "5"))
GST_PIPELINE_OVERRIDE = os.environ.get("GST_PIPELINE", "").strip()
GST_DECODER = os.environ.get("GST_DECODER", "").strip()


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("gst-probe")


def select_decoder() -> str:
    if GST_DECODER:
        return GST_DECODER

    for name in ("nvh264dec", "vaapih264dec", "avdec_h264"):
        try:
            if Gst.ElementFactory.find(name) is not None:
                return name
        except Exception:
            continue
    return "avdec_h264"


def build_pipeline() -> str:
    if GST_PIPELINE_OVERRIDE:
        logger.info("Using GST_PIPELINE override")
        return GST_PIPELINE_OVERRIDE

    decoder = select_decoder()
    if decoder == "nvh264dec":
        logger.info("Decoder: nvh264dec (NVIDIA)")
    elif decoder == "vaapih264dec":
        logger.info("Decoder: vaapih264dec (VAAPI)")
    else:
        logger.info("Decoder: avdec_h264 (software)")

    pipeline = (
        f"rtspsrc location={RTSP_URL} latency=0 protocols=tcp ! "
        "rtph264depay ! h264parse ! "
        f"{decoder} ! videoconvert ! "
        "video/x-raw,format=BGR ! "
        "appsink name=sink emit-signals=false sync=false max-buffers=1 drop=true"
    )
    return pipeline


def main():
    if not GST_AVAILABLE:
        return 1

    Gst.init(None)

    pipeline_str = build_pipeline()
    logger.info(f"Pipeline: {pipeline_str}")

    pipeline = Gst.parse_launch(pipeline_str)
    appsink = pipeline.get_by_name("sink")
    if appsink is None:
        logger.error("appsink not found in pipeline")
        return 1
    # Some GI builds don't expose AppSink.cast; emit(...) works either way.
    if hasattr(GstApp.AppSink, "cast"):
        appsink = GstApp.AppSink.cast(appsink)

    appsink.set_property("emit-signals", False)
    appsink.set_property("sync", False)
    appsink.set_property("max-buffers", 1)
    appsink.set_property("drop", True)
    logger.info(f"AppSink has try_pull_sample: {hasattr(appsink, 'try_pull_sample')}")

    pipeline.set_state(Gst.State.PLAYING)

    bus = pipeline.get_bus()
    msg = bus.timed_pop_filtered(
        5 * Gst.SECOND,
        Gst.MessageType.ERROR | Gst.MessageType.STATE_CHANGED,
    )
    if msg and msg.type == Gst.MessageType.ERROR:
        err, debug = msg.parse_error()
        logger.error(f"GStreamer error: {err.message}")
        if debug:
            logger.error(f"Debug info: {debug}")
        pipeline.set_state(Gst.State.NULL)
        return 1

    logger.info("GStreamer pipeline started")

    frames = 0
    last_log = time.time()
    last_sample_time = time.time()
    warned_no_samples = False

    try:
        while True:
            # Check for async errors while running
            msg = bus.timed_pop_filtered(
                0,
                Gst.MessageType.ERROR | Gst.MessageType.EOS,
            )
            if msg:
                if msg.type == Gst.MessageType.ERROR:
                    err, debug = msg.parse_error()
                    logger.error(f"GStreamer error: {err.message}")
                    if debug:
                        logger.error(f"Debug info: {debug}")
                    break
                if msg.type == Gst.MessageType.EOS:
                    logger.warning("GStreamer EOS reached")
                    break

            sample = None
            timeout_ns = 100 * Gst.MSECOND
            if hasattr(appsink, "try_pull_sample"):
                sample = appsink.try_pull_sample(timeout_ns)
            else:
                sample = appsink.emit("try-pull-sample", timeout_ns)

            if sample is None:
                if time.time() - last_sample_time >= LOG_INTERVAL and not warned_no_samples:
                    logger.warning("No samples received yet (still waiting on RTSP frames)")
                    warned_no_samples = True
                continue

            frames += 1
            last_sample_time = time.time()
            warned_no_samples = False
            now = time.time()
            if now - last_log >= LOG_INTERVAL:
                fps = frames / (now - last_log)
                logger.info(f"[GST-PROBE] FPS: {fps:.1f} | Frames: {frames}")
                frames = 0
                last_log = now

    except KeyboardInterrupt:
        logger.info("Stopping gst-probe")
    finally:
        pipeline.set_state(Gst.State.NULL)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
