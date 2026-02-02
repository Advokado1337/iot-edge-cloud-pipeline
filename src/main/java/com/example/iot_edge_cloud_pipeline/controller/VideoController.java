package com.example.iot_edge_cloud_pipeline.controller;

import com.example.iot_edge_cloud_pipeline.handler.VideoWebSocketHandler;
import com.example.iot_edge_cloud_pipeline.service.VideoStreamService;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.Map;

@RestController
@RequestMapping("/api/video")
@CrossOrigin(origins = "*")
public class VideoController {

    private final VideoStreamService videoStreamService;
    private final VideoWebSocketHandler webSocketHandler;

    public VideoController(VideoStreamService videoStreamService, VideoWebSocketHandler webSocketHandler) {
        this.videoStreamService = videoStreamService;
        this.webSocketHandler = webSocketHandler;
    }

    @GetMapping("/latest-frame")
    public ResponseEntity<byte[]> getLatestFrame() {
        byte[] frame = videoStreamService.getLatestFrame();

        if (frame == null) {
            return ResponseEntity.status(HttpStatus.NO_CONTENT).build();
        }

        return ResponseEntity.ok()
                .contentType(MediaType.IMAGE_JPEG)
                .header("X-Frame-Id", String.valueOf(videoStreamService.getLatestFrameId()))
                .body(frame);
    }

    @GetMapping("/latest-result")
    public ResponseEntity<Map<String, Object>> getLatestAiResult() {
        String result = videoStreamService.getLatestAiResult();
        Long frameId = videoStreamService.getLatestAiFrameId();

        if (result == null) {
            return ResponseEntity.status(HttpStatus.NO_CONTENT).build();
        }

        Map<String, Object> response = new HashMap<>();
        response.put("frameId", frameId);
        response.put("aiResult", result);
        response.put("timestamp", System.currentTimeMillis());

        return ResponseEntity.ok()
                .contentType(MediaType.APPLICATION_JSON)
                .body(response);
    }

    @GetMapping("/status")
    public ResponseEntity<Map<String, Object>> getStatus() {
        Map<String, Object> status = new HashMap<>();
        status.put("running", videoStreamService.isRunning());
        status.put("frames_processed", videoStreamService.getFrameCount());
        status.put("stream_info", videoStreamService.getStreamInfo());
        status.put("websocket_clients", webSocketHandler.getConnectedClientCount());
        status.put("websocket_stats", webSocketHandler.getStats());

        return ResponseEntity.ok(status);
    }

    @PostMapping("/start")
    public ResponseEntity<Map<String, String>> startStream() {
        videoStreamService.start();
        Map<String, String> response = new HashMap<>();
        response.put("status", "started");
        response.put("message", "Video stream processing started");
        return ResponseEntity.ok(response);
    }

    @PostMapping("/stop")
    public ResponseEntity<Map<String, String>> stopStream() {
        videoStreamService.stop();
        Map<String, String> response = new HashMap<>();
        response.put("status", "stopped");
        response.put("message", "Video stream processing stopped");
        return ResponseEntity.ok(response);
    }
}
