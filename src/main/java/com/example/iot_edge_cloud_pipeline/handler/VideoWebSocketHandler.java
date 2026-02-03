package com.example.iot_edge_cloud_pipeline.handler;

import org.springframework.stereotype.Component;
import org.springframework.web.socket.BinaryMessage;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.AbstractWebSocketHandler;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * WebSocket handler for real-time video frame and AI result streaming.
 * 
 * This handler maintains active WebSocket sessions and broadcasts:
 * - Binary messages: JPEG frames (with frame ID header)
 * - Text messages: JSON containing AI results, metrics, and frame sync info
 * 
 * Benefits over HTTP polling:
 * - Eliminates polling jitter (~50-100ms improvement)
 * - Reduces server load (1 connection vs 15+ requests/sec per client)
 * - Immediate push when new data is available
 * - Better frame/AI result synchronization
 */
@Component
public class VideoWebSocketHandler extends AbstractWebSocketHandler {

    // Thread-safe set of active WebSocket sessions
    private final Set<WebSocketSession> sessions = ConcurrentHashMap.newKeySet();

    // Per-session locks to prevent concurrent writes (WebSocket sessions are NOT
    // thread-safe)
    private final Map<String, Object> sessionLocks = new ConcurrentHashMap<>();

    // Metrics
    private final AtomicLong totalFramesBroadcast = new AtomicLong(0);
    private final AtomicLong totalAiResultsBroadcast = new AtomicLong(0);
    private final AtomicLong broadcastErrors = new AtomicLong(0);

    @Override
    public void afterConnectionEstablished(WebSocketSession session) throws Exception {
        sessions.add(session);
        sessionLocks.put(session.getId(), new Object());
        System.out.println("[WS] Client connected: " + session.getId() +
                " (total clients: " + sessions.size() + ")");

        // Send initial connection acknowledgment
        String ack = String.format(
                "{\"type\":\"connected\",\"sessionId\":\"%s\",\"timestamp\":%d}",
                session.getId(), System.currentTimeMillis());
        session.sendMessage(new TextMessage(ack));
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) throws Exception {
        sessions.remove(session);
        sessionLocks.remove(session.getId());
        System.out.println("[WS] Client disconnected: " + session.getId() +
                " (reason: " + status.getReason() + ", total clients: " + sessions.size() + ")");
    }

    @Override
    public void handleTransportError(WebSocketSession session, Throwable exception) throws Exception {
        System.err.println("[WS] Transport error for session " + session.getId() + ": " + exception.getMessage());
        sessions.remove(session);
    }

    @Override
    protected void handleTextMessage(WebSocketSession session, TextMessage message) throws Exception {
        // Handle incoming messages from clients (e.g., configuration changes, pings)
        String payload = message.getPayload();

        if (payload.contains("\"type\":\"ping\"")) {
            // Respond to ping with pong
            String pong = String.format(
                    "{\"type\":\"pong\",\"timestamp\":%d}",
                    System.currentTimeMillis());
            session.sendMessage(new TextMessage(pong));
        }
    }

    /**
     * Broadcast a video frame to all connected clients.
     * Frame is sent as binary with a 8-byte header containing the frame ID.
     * 
     * @param frameData JPEG-encoded frame bytes
     * @param frameId   Monotonically increasing frame identifier
     */
    public void broadcastFrame(byte[] frameData, long frameId) {
        if (sessions.isEmpty()) {
            return;
        }

        // Create binary message with frame ID header (8 bytes) + frame data
        ByteBuffer buffer = ByteBuffer.allocate(8 + frameData.length);
        buffer.putLong(frameId);
        buffer.put(frameData);
        buffer.flip();

        BinaryMessage message = new BinaryMessage(buffer);

        int successCount = 0;
        for (WebSocketSession session : sessions) {
            if (session.isOpen()) {
                Object lock = sessionLocks.get(session.getId());
                if (lock == null)
                    continue;

                try {
                    synchronized (lock) {
                        if (session.isOpen()) {
                            session.sendMessage(message);
                            successCount++;
                        }
                    }
                } catch (IOException e) {
                    broadcastErrors.incrementAndGet();
                    // Don't log every error to reduce spam
                }
            }
        }

        if (successCount > 0) {
            totalFramesBroadcast.incrementAndGet();
        }
    }

    /**
     * Broadcast AI inference results to all connected clients.
     * 
     * @param aiResult        JSON string from AI service
     * @param frameId         Frame ID that was processed
     * @param inferenceTimeMs Time taken for inference in milliseconds
     */
    public void broadcastAiResult(String aiResult, long frameId, long inferenceTimeMs) {
        if (sessions.isEmpty()) {
            return;
        }

        String message = String.format(
                "{\"type\":\"ai_result\",\"frameId\":%d,\"inferenceMs\":%d,\"timestamp\":%d,\"aiResult\":%s}",
                frameId, inferenceTimeMs, System.currentTimeMillis(), aiResult);

        TextMessage textMessage = new TextMessage(message);

        int successCount = 0;
        for (WebSocketSession session : sessions) {
            if (session.isOpen()) {
                Object lock = sessionLocks.get(session.getId());
                if (lock == null)
                    continue;

                try {
                    synchronized (lock) {
                        if (session.isOpen()) {
                            session.sendMessage(textMessage);
                            successCount++;
                        }
                    }
                } catch (IOException e) {
                    broadcastErrors.incrementAndGet();
                    // Don't log every error to reduce spam
                }
            }
        }

        if (successCount > 0) {
            totalAiResultsBroadcast.incrementAndGet();
        }
    }

    /**
     * Broadcast performance metrics to all connected clients.
     * Called periodically to keep clients informed of system health.
     * 
     * @param fps           Current frames per second
     * @param avgGrabMs     Average frame grab time in milliseconds
     * @param avgEncodeMs   Average encode time in milliseconds
     * @param framesSkipped Number of frames skipped due to AI queue full
     */
    public void broadcastMetrics(double fps, double avgGrabMs, double avgEncodeMs, long framesSkipped) {
        if (sessions.isEmpty()) {
            return;
        }

        String message = String.format(
                "{\"type\":\"metrics\",\"fps\":%.1f,\"avgGrabMs\":%.1f,\"avgEncodeMs\":%.1f,\"framesSkipped\":%d,\"connectedClients\":%d,\"timestamp\":%d}",
                fps, avgGrabMs, avgEncodeMs, framesSkipped, sessions.size(), System.currentTimeMillis());

        TextMessage textMessage = new TextMessage(message);

        for (WebSocketSession session : sessions) {
            if (session.isOpen()) {
                Object lock = sessionLocks.get(session.getId());
                if (lock == null)
                    continue;

                try {
                    synchronized (lock) {
                        if (session.isOpen()) {
                            session.sendMessage(textMessage);
                        }
                    }
                } catch (IOException e) {
                    // Metrics broadcast failure is not critical
                }
            }
        }
    }

    /**
     * Get the number of currently connected WebSocket clients.
     */
    public int getConnectedClientCount() {
        return sessions.size();
    }

    /**
     * Get WebSocket statistics for monitoring.
     */
    public String getStats() {
        return String.format(
                "Clients: %d, Frames broadcast: %d, AI results broadcast: %d, Errors: %d",
                sessions.size(), totalFramesBroadcast.get(), totalAiResultsBroadcast.get(), broadcastErrors.get());
    }
}
