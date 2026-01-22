package com.example.iot_edge_cloud_pipeline.service;

import org.springframework.stereotype.Service;

@Service
public class SensorDataService {

    public void processSensorData(String topic, String payload) {
        System.out.println("Processing sensor data...");

        // routes, this seems silly but illustrates processing logic
        if (topic.startsWith("sensor/temperature")) {
            processTemperature(payload);
        }
        // } else if (topic.startsWith("sensor/humidity")) {
        // processHumidity(payload);
        // } else if (topic.startsWith("sensor/pressure")) {
        // processPressure(payload);
        // } else {
        // processGenericSensor(topic, payload);
        // }
    }

    private void processTemperature(String payload) {
        System.out.println("Temperature data: " + payload);
        // TODO: parse JSON, validate, save to database or send to ai inference,
        // implement controller for dashboard requests
    }

    // private void processHumidity(String payload) {
    // System.out.println("Humidity data: " + payload);
    // }

    // private void processPressure(String payload) {
    // System.out.println("Pressure data: " + payload);
    // }

    // private void processGenericSensor(String topic, String payload) {
    // System.out.println("Generic sensor [" + topic + "]: " + payload);
    // }
}
