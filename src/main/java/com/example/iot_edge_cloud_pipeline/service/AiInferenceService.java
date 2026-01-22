package com.example.iot_edge_cloud_pipeline.service;

import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;

@Service
public class AiInferenceService {

    private final RestTemplate restTemplate;
    private final String aiServiceUrl;

    public AiInferenceService() {
        this.restTemplate = new RestTemplate();
        // TODO: move to application.properties
        this.aiServiceUrl = "http://localhost:5000/predict";
    }

    public String sendForInference(String sensorType, String jsonPayload) {
        try {
            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.APPLICATION_JSON);

            String requestBody = String.format(
                    "{\"sensor_type\": \"%s\", \"data\": %s}",
                    sensorType,
                    jsonPayload);

            HttpEntity<String> request = new HttpEntity<>(requestBody, headers);

            System.out.println("Sending to AI: " + aiServiceUrl);
            System.out.println("Request: " + requestBody);

            ResponseEntity<String> response = restTemplate.postForEntity(
                    aiServiceUrl,
                    request,
                    String.class);

            String result = response.getBody();
            System.out.println("AI Response: " + result);

            return result;

        } catch (Exception e) {
            System.err.println("AI service error: " + e.getMessage());
            return "{\"error\": \"AI service unavailable\", \"message\": \"" + e.getMessage() + "\"}";
        }
    }

    public boolean isAvailable() {
        try {
            restTemplate.getForEntity(aiServiceUrl.replace("/predict", "/health"), String.class);
            return true;
        } catch (Exception e) {
            return false;
        }
    }
}
