package com.example.iot_edge_cloud_pipeline.handler;

import org.springframework.integration.annotation.ServiceActivator;
import org.springframework.integration.mqtt.support.MqttHeaders;
import org.springframework.messaging.handler.annotation.Header;
import org.springframework.messaging.handler.annotation.Payload;
import org.springframework.stereotype.Component;

import com.example.iot_edge_cloud_pipeline.service.MqttSensorDataService;

@Component
public class MqttMessageHandler {

    private final MqttSensorDataService sensorService;

    public MqttMessageHandler(MqttSensorDataService sensorService) {
        this.sensorService = sensorService;
    }

    @ServiceActivator(inputChannel = "mqttInputChannel")
    public void handleSensorData(
            @Payload String payload,
            @Header(MqttHeaders.RECEIVED_TOPIC) String topic) {

        try {
            System.out.println("MQTT Message Received:");
            System.out.println("Topic: " + topic);
            System.out.println("Payload: " + payload);

            // send to service layer for processing
            sensorService.processSensorData(topic, payload);
        } catch (Exception e) {
            System.err.println("Error processing message: " + e.getMessage());
            e.printStackTrace();
            throw e;
        }
    }

    @ServiceActivator(inputChannel = "mqttErrorChannel")
    public void handleError(Exception error) {
        System.err.println("MQTT Error: " + error.getMessage());
        error.printStackTrace();

        // could send alerts, log to monitoring system, etc.
    }
}
