package com.example.iot_edge_cloud_pipeline.service;

import com.example.iot_edge_cloud_pipeline.handler.VideoWebSocketHandler;
import org.bytedeco.javacv.FFmpegFrameGrabber;
import org.bytedeco.javacv.Frame;
import org.bytedeco.javacv.Java2DFrameConverter;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import javax.imageio.ImageIO;
import javax.imageio.ImageWriteParam;
import javax.imageio.ImageWriter;
import javax.imageio.stream.ImageOutputStream;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.util.Iterator;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

@Service
public class VideoStreamService {

    private final AiInferenceService aiInferenceService;
    private final VideoWebSocketHandler webSocketHandler;
    private final String rtspUrl;
    private final int frameRate;
    private final boolean enabled;
    private final float jpegQuality;

    private FFmpegFrameGrabber grabber;
    private Thread processingThread;
    private final ExecutorService aiExecutor;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicInteger aiInflight = new AtomicInteger(0);
    private final AtomicReference<byte[]> latestFrame = new AtomicReference<>();
    private final AtomicReference<String> latestAiResult = new AtomicReference<>();
    private final AtomicReference<Long> latestFrameId = new AtomicReference<>(0L);
    private final AtomicReference<Long> latestAiFrameId = new AtomicReference<>(0L);
    private long frameCount = 0;
    private long reconnectAttempts = 0;
    private long framesSkipped = 0;

    private static final int MAX_RECONNECT_ATTEMPTS = 20;
    private static final long RECONNECT_DELAY_MS = 2000;

    public VideoStreamService(
            AiInferenceService aiInferenceService,
            VideoWebSocketHandler webSocketHandler,
            @Value("${rtsp.stream.url}") String rtspUrl,
            @Value("${rtsp.frame.rate}") int frameRate,
            @Value("${rtsp.enabled}") boolean enabled,
            @Value("${rtsp.jpeg.quality}") float jpegQuality,
            @Value("${rtsp.ai.concurrent:2}") int aiConcurrent) {
        this.aiInferenceService = aiInferenceService;
        this.webSocketHandler = webSocketHandler;
        this.rtspUrl = rtspUrl;
        this.frameRate = frameRate;
        this.enabled = enabled;
        this.jpegQuality = jpegQuality;
        this.aiExecutor = Executors.newFixedThreadPool(Math.max(1, aiConcurrent));
    }

    public void start() {
        if (!enabled) {
            System.out.println("[VIDEO] RTSP processing disabled in configuration");
            return;
        }

        if (running.get()) {
            System.out.println("[VIDEO] Video stream already running");
            return;
        }

        running.set(true);
        processingThread = new Thread(this::processStream);
        processingThread.setName("RTSP-Stream-Processor");
        processingThread.start();
        System.out.println("[VIDEO] Started RTSP stream processing: " + rtspUrl);
    }

    public void stop() {
        running.set(false);
        aiExecutor.shutdown();
        if (grabber != null) {
            try {
                grabber.stop();
                grabber.release();
            } catch (Exception e) {
                System.err.println("[VIDEO] Error stopping grabber: " + e.getMessage());
            }
        }
        System.out.println("[VIDEO] Stopped RTSP stream processing");
    }

    private void processStream() {
        Java2DFrameConverter converter = new Java2DFrameConverter();

        while (running.get() && reconnectAttempts < MAX_RECONNECT_ATTEMPTS) {
            try {
                // low-latency options
                grabber = new FFmpegFrameGrabber(rtspUrl);
                grabber.setOption("rtsp_transport", "tcp");
                grabber.setOption("fflags", "nobuffer"); // Disable buffering
                grabber.setOption("flags", "low_delay"); // Low delay mode
                grabber.setOption("probesize", "32"); // Minimize probe size
                grabber.setOption("analyzeduration", "0"); // Skip analysis
                // Suppress FFmpeg warnings (only show errors)
                org.bytedeco.ffmpeg.global.avutil.av_log_set_level(org.bytedeco.ffmpeg.global.avutil.AV_LOG_ERROR);
                grabber.start();

                // Get actual stream FPS and calculate skip interval
                double sourceFps = grabber.getFrameRate();
                if (sourceFps <= 0) {
                    sourceFps = 30.0; // fallback
                    System.out.println("[VIDEO] Warning: Could not detect stream FPS, assuming 30fps");
                }

                // Calculate how many frames to skip based on desired frame rate
                int skipFrames = Math.max(1, (int) Math.round(sourceFps / frameRate));

                System.out.println("[VIDEO] Connected to RTSP stream");
                System.out.println("[VIDEO] Video: " + grabber.getImageWidth() + "x" + grabber.getImageHeight() +
                        " @ " + sourceFps + " fps");
                System.out.println("[VIDEO] Processing every " + skipFrames + " frame(s) (~" + frameRate + " fps)");

                // Reset reconnect counter on successful connection
                reconnectAttempts = 0;

                Frame frame;
                int frameCounter = 0;
                long lastLogTime = System.currentTimeMillis();
                long totalGrabTime = 0;
                long totalEncodeTime = 0;
                int processedInPeriod = 0;

                while (running.get()) {
                    long grabStart = System.nanoTime();
                    frame = grabber.grabImage();
                    long grabTime = (System.nanoTime() - grabStart) / 1_000_000; // ms
                    totalGrabTime += grabTime;

                    if (frame == null) {
                        System.err.println("[VIDEO] Stream frame is null, possible network hiccup");
                        throw new RuntimeException("Frame grab failed");
                    }

                    frameCounter++;

                    // Process every Nth frame based on calculated skip interval
                    if (frameCounter % skipFrames == 0) {
                        BufferedImage image = converter.convert(frame);
                        if (image != null) {
                            frameCount++; // Increment BEFORE processing so logs show correct count
                            long encodeStart = System.nanoTime();
                            processFrame(image);
                            long encodeTime = (System.nanoTime() - encodeStart) / 1_000_000; // ms
                            totalEncodeTime += encodeTime;
                            processedInPeriod++;

                            // Log performance stats every 5 seconds
                            long now = System.currentTimeMillis();
                            if (now - lastLogTime >= 5000) {
                                double avgGrab = totalGrabTime / (double) processedInPeriod;
                                double avgEncode = totalEncodeTime / (double) processedInPeriod;
                                double fps = processedInPeriod / 5.0;

                                System.out.println(String.format(
                                        "[PERF] Last 5s: Avg grab=%.1fms, Avg encode=%.1fms, Processed=%d, Skipped=%d, WS clients=%d",
                                        avgGrab, avgEncode, processedInPeriod, framesSkipped,
                                        webSocketHandler.getConnectedClientCount()));

                                // Broadcast metrics to WebSocket clients
                                webSocketHandler.broadcastMetrics(fps, avgGrab, avgEncode, framesSkipped);

                                lastLogTime = now;
                                totalGrabTime = 0;
                                totalEncodeTime = 0;
                                processedInPeriod = 0;
                            }
                        }
                    }
                }

                // Clean exit (running set to false)
                break;

            } catch (Exception e) {
                reconnectAttempts++;
                System.err.println("[VIDEO] Stream error: " + e.getMessage());

                if (reconnectAttempts < MAX_RECONNECT_ATTEMPTS && running.get()) {
                    System.out.println("[VIDEO] Reconnecting in " + RECONNECT_DELAY_MS + "ms... (attempt " +
                            reconnectAttempts + "/" + MAX_RECONNECT_ATTEMPTS + ")");
                    try {
                        Thread.sleep(RECONNECT_DELAY_MS);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        break;
                    }
                } else {
                    System.err.println("[VIDEO] Max reconnect attempts reached or stopped");
                    break;
                }
            } finally {
                if (grabber != null) {
                    try {
                        grabber.stop();
                        grabber.release();
                    } catch (Exception e) {
                        // Ignore cleanup errors
                    }
                    grabber = null;
                }
            }
        }

        converter.close();
        System.out.println("[VIDEO] Stream processing terminated");
    }

    private void processFrame(BufferedImage image) {
        try {
            // Downscale image to 640x360 for AI inference (saves bandwidth + faster
            // inference)
            int targetWidth = 640;
            int targetHeight = 360;
            BufferedImage scaledImage = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
            Graphics2D g2d = scaledImage.createGraphics();
            g2d.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g2d.drawImage(image, 0, 0, targetWidth, targetHeight, null);
            g2d.dispose();

            // Convert downscaled image to byte array with high quality JPEG encoding
            ByteArrayOutputStream baos = new ByteArrayOutputStream();

            // Get JPEG writer and configure quality
            Iterator<ImageWriter> writers = ImageIO.getImageWritersByFormatName("jpg");
            ImageWriter writer = writers.next();

            ImageOutputStream ios = ImageIO.createImageOutputStream(baos);
            writer.setOutput(ios);

            ImageWriteParam param = writer.getDefaultWriteParam();
            if (param.canWriteCompressed()) {
                param.setCompressionMode(ImageWriteParam.MODE_EXPLICIT);
                param.setCompressionQuality(jpegQuality);
            }

            writer.write(null, new javax.imageio.IIOImage(scaledImage, null, null), param);
            writer.dispose();
            ios.close();

            byte[] imageBytes = baos.toByteArray();

            // Store latest frame for dashboard immediately (downscaled version)
            latestFrame.set(imageBytes);
            latestFrameId.set(frameCount);

            // Broadcast frame via WebSocket (immediate push to all connected clients)
            webSocketHandler.broadcastFrame(imageBytes, frameCount);

            // Send to AI service with limited concurrency to avoid queue buildup.
            // Allows up to 'aiConcurrent' in-flight requests (configured in
            // application.properties)
            if (aiInflight.get() < ((java.util.concurrent.ThreadPoolExecutor) aiExecutor).getMaximumPoolSize()) {
                aiInflight.incrementAndGet();
                long timestamp = System.currentTimeMillis();
                String cameraId = "gateway-rtsp-stream";
                long currentFrameNum = frameCount;

                aiExecutor.submit(() -> {
                    long inferenceStart = System.currentTimeMillis();
                    try {
                        String aiResult = aiInferenceService.sendImageForInference(imageBytes, cameraId, timestamp);
                        long inferenceTime = System.currentTimeMillis() - inferenceStart;

                        latestAiResult.set(aiResult);
                        latestAiFrameId.set(currentFrameNum);

                        // Broadcast AI result via WebSocket (immediate push)
                        webSocketHandler.broadcastAiResult(aiResult, currentFrameNum, inferenceTime);

                        System.out.println("[AI] Inference complete for frame #" + currentFrameNum +
                                " (" + inferenceTime + "ms)");
                    } catch (Exception e) {
                        System.err
                                .println("[AI] Inference error for frame #" + currentFrameNum + ": " + e.getMessage());
                    } finally {
                        aiInflight.decrementAndGet();
                    }
                });
            } else {
                framesSkipped++;
                if (framesSkipped % 10 == 0) {
                    System.out.println("[AI] Skipped " + framesSkipped + " frames (AI queue full)");
                }
            }

            System.out.println("[VIDEO] Captured frame #" + frameCount + " (" + imageBytes.length + " bytes)");

        } catch (Exception e) {
            System.err.println("[VIDEO] Frame processing error: " + e.getMessage());
        }
    }

    public byte[] getLatestFrame() {
        return latestFrame.get();
    }

    public Long getLatestFrameId() {
        return latestFrameId.get();
    }

    public String getLatestAiResult() {
        return latestAiResult.get();
    }

    public Long getLatestAiFrameId() {
        return latestAiFrameId.get();
    }

    public boolean isRunning() {
        return running.get();
    }

    public long getFrameCount() {
        return frameCount;
    }

    public String getStreamInfo() {
        if (!running.get()) {
            return "Stream not running";
        }
        try {
            return String.format("Stream: %s, Resolution: %dx%d, FPS: %.2f, Frames processed: %d",
                    rtspUrl,
                    grabber.getImageWidth(),
                    grabber.getImageHeight(),
                    grabber.getFrameRate(),
                    frameCount);
        } catch (Exception e) {
            return "Stream info unavailable";
        }
    }
}
