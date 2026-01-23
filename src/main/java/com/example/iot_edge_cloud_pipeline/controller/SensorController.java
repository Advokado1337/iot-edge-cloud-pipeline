package com.example.iot_edge_cloud_pipeline.controller;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

@RestController
@RequestMapping("/api/sensors")
@CrossOrigin(origins = "*")
public class SensorController {

    private final Map<String, Map<String, Object>> latestReadings = new ConcurrentHashMap<>();

    public void updateSensorReading(String sensorType, String topic, String payload, String aiResult) {
        Map<String, Object> reading = new HashMap<>();
        reading.put("type", sensorType);
        reading.put("topic", topic);
        reading.put("payload", payload);
        reading.put("aiResult", aiResult);
        reading.put("timestamp", System.currentTimeMillis());

        latestReadings.put(sensorType, reading);
    }

    @GetMapping("/latest")
    public ResponseEntity<Map<String, Map<String, Object>>> getAllLatestReadings() {
        return ResponseEntity.ok(latestReadings);
    }

    @GetMapping("/latest/{type}")
    public ResponseEntity<Map<String, Object>> getLatestReading(@PathVariable String type) {
        Map<String, Object> reading = latestReadings.get(type);

        if (reading == null) {
            return ResponseEntity.noContent().build();
        }

        return ResponseEntity.ok(reading);
    }

    @GetMapping("/types")
    public ResponseEntity<Map<String, Object>> getSensorTypes() {
        Map<String, Object> response = new HashMap<>();
        response.put("types", latestReadings.keySet());
        response.put("count", latestReadings.size());
        return ResponseEntity.ok(response);
    }
}
