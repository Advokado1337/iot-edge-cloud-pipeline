package com.example.iot_edge_cloud_pipeline.config;

import com.example.iot_edge_cloud_pipeline.handler.VideoWebSocketHandler;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.socket.config.annotation.EnableWebSocket;
import org.springframework.web.socket.config.annotation.WebSocketConfigurer;
import org.springframework.web.socket.config.annotation.WebSocketHandlerRegistry;

/**
 * WebSocket configuration for real-time video and AI streaming.
 * 
 * This replaces HTTP polling with push-based updates, reducing latency
 * and server load. The WebSocket endpoint is available at /ws/video
 * and works with both Kubernetes and Docker Compose deployments since
 * it uses the same HTTP port (8080) for the WebSocket upgrade.
 */
@Configuration
@EnableWebSocket
public class WebSocketConfig implements WebSocketConfigurer {

    private final VideoWebSocketHandler videoWebSocketHandler;

    public WebSocketConfig(VideoWebSocketHandler videoWebSocketHandler) {
        this.videoWebSocketHandler = videoWebSocketHandler;
    }

    @Override
    public void registerWebSocketHandlers(WebSocketHandlerRegistry registry) {
        // Register WebSocket handler at /ws/video
        // Allow all origins for development (matching CorsConfig behavior)
        registry.addHandler(videoWebSocketHandler, "/ws/video")
                .setAllowedOrigins("*");
    }
}
