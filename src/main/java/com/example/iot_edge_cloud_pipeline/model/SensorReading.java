package com.example.iot_edge_cloud_pipeline.model;

import com.fasterxml.jackson.databind.JsonNode;
import java.time.Instant;

public class SensorReading {

    private String topic;
    private JsonNode data;
    private String timestamp;
    private String sensorType;

    public SensorReading(String topic, JsonNode data) {
        this.topic = topic;
        this.data = data;
        this.timestamp = Instant.now().toString();
        this.sensorType = extractSensorType(topic);
    }

    private String extractSensorType(String topic) {
        String[] parts = topic.split("/");
        return parts.length > 1 ? parts[1] : "unknown";
    }

    public double getNumericValue(String field) {
        return data.has(field) ? data.get(field).asDouble() : 0.0;
    }

    public String getStringValue(String field) {
        return data.has(field) ? data.get(field).asText() : "";
    }

    public boolean hasField(String field) {
        return data.has(field);
    }

    public JsonNode getData() {
        return data;
    }

    public String getRawJson() {
        return data.toString();
    }

    public String getTopic() {
        return topic;
    }

    public void setTopic(String topic) {
        this.topic = topic;
    }

    public String getTimestamp() {
        return timestamp;
    }

    public void setTimestamp(String timestamp) {
        this.timestamp = timestamp;
    }

    public String getSensorType() {
        return sensorType;
    }

    public void setSensorType(String sensorType) {
        this.sensorType = sensorType;
    }

    @Override
    public String toString() {
        return "SensorReading{" +
                "topic='" + topic + '\'' +
                ", sensorType='" + sensorType + '\'' +
                ", timestamp='" + timestamp + '\'' +
                ", data=" + data +
                '}';
    }
}
