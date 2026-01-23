package com.example.iot_edge_cloud_pipeline.service;

import org.springframework.stereotype.Service;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.JsonNode;
import com.example.iot_edge_cloud_pipeline.model.SensorReading;
import com.example.iot_edge_cloud_pipeline.controller.SensorController;

@Service
public class MqttSensorDataService {

    private final ObjectMapper objectMapper = new ObjectMapper();
    private final AiInferenceService aiService;
    private final SensorController sensorController;

    public MqttSensorDataService(AiInferenceService aiService, SensorController sensorController) {
        this.aiService = aiService;
        this.sensorController = sensorController;
    }

    public void processSensorData(String topic, String payload) {
        try {
            JsonNode data = objectMapper.readTree(payload);

            SensorReading reading = new SensorReading(topic, data);

            System.out.println("Sensor Type: " + reading.getSensorType());
            System.out.println("Topic: " + reading.getTopic());
            System.out.println("Timestamp: " + reading.getTimestamp());

            processReading(reading);

        } catch (Exception e) {
            System.err.println("Error processing sensor data: " + e.getMessage());
            e.printStackTrace();
        }
    }

    private void processReading(SensorReading reading) {
        String type = reading.getSensorType();

        switch (type) {
            case "temperature":
                processTemperature(reading);
                break;
            case "humidity":
                processHumidity(reading);
                break;
            case "pressure":
                processPressure(reading);
                break;
            case "motion":
                processMotion(reading);
                break;
            default:
                processGeneric(reading);
        }
    }

    private void processTemperature(SensorReading reading) {
        double temp = reading.getNumericValue("temperature");
        String unit = reading.getStringValue("unit");

        System.out.println("Temperature: " + temp + (unit.isEmpty() ? "°C" : unit));

        String aiResult = aiService.sendForInference("temperature", reading.getRawJson());
        System.out.println("AI Analysis: " + aiResult);

        // store for dashboard
        sensorController.updateSensorReading(
                reading.getSensorType(),
                reading.getTopic(),
                reading.getRawJson(),
                aiResult);
    }

    private void processHumidity(SensorReading reading) {
        double humidity = reading.getNumericValue("humidity");
        String unit = reading.getStringValue("unit");

        System.out.println("Humidity: " + humidity + (unit.isEmpty() ? "%" : unit));

        // store for dashboard
        sensorController.updateSensorReading(
                reading.getSensorType(),
                reading.getTopic(),
                reading.getRawJson(),
                null);
    }

    private void processPressure(SensorReading reading) {
        double pressure = reading.getNumericValue("pressure");
        String unit = reading.getStringValue("unit");

        System.out.println("Pressure: " + pressure + (unit.isEmpty() ? " hPa" : unit));
    }

    private void processMotion(SensorReading reading) {
        String status = reading.getStringValue("status");
        boolean detected = reading.hasField("motion") ? reading.getData().get("motion").asBoolean() : false;

        System.out.println("Motion: " + (detected ? "DETECTED" : status));
    }

    private void processGeneric(SensorReading reading) {
        System.out.println("Generic sensor data: " + reading.getRawJson());
    }
}
