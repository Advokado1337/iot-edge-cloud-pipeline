package com.example.iot_edge_cloud_pipeline.service;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.core.io.ByteArrayResource;

@Service
public class AiInferenceService {

    private final RestTemplate restTemplate;
    private final String aiServiceBaseUrl;
    private final String predictEndpoint;
    private final String predictImageEndpoint;

    public AiInferenceService(
            @Value("${ai.service.url}") String aiServiceBaseUrl,
            @Value("${ai.service.predict.endpoint}") String predictEndpoint,
            @Value("${ai.service.predict.image.endpoint}") String predictImageEndpoint) {
        this.restTemplate = new RestTemplate();
        this.aiServiceBaseUrl = aiServiceBaseUrl;
        this.predictEndpoint = predictEndpoint;
        this.predictImageEndpoint = predictImageEndpoint;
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
            String url = aiServiceBaseUrl + predictEndpoint;

            System.out.println("[GATEWAY] Sending sensor data to AI: " + url);

            ResponseEntity<String> response = restTemplate.postForEntity(
                    url,
                    request,
                    String.class);

            String result = response.getBody();
            System.out.println("[GATEWAY] AI Response: " + result);

            return result;

        } catch (Exception e) {
            System.err.println("[GATEWAY] AI service error: " + e.getMessage());
            return "{\"error\": \"AI service unavailable\", \"message\": \"" + e.getMessage() + "\"}";
        }
    }

    public String sendImageForInference(byte[] imageData, String cameraId, long timestamp) {
        try {
            long startTime = System.currentTimeMillis();

            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.MULTIPART_FORM_DATA);

            MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();

            ByteArrayResource fileResource = new ByteArrayResource(imageData) {
                @Override
                public String getFilename() {
                    return "frame.jpg";
                }
            };

            body.add("file", fileResource);
            body.add("camera_id", cameraId);
            body.add("timestamp", String.valueOf(timestamp));

            HttpEntity<MultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
            String url = aiServiceBaseUrl + predictImageEndpoint;

            long uploadStart = System.currentTimeMillis();
            ResponseEntity<String> response = restTemplate.postForEntity(
                    url,
                    request,
                    String.class);
            long uploadTime = System.currentTimeMillis() - uploadStart;
            long totalTime = System.currentTimeMillis() - startTime;

            String result = response.getBody();
            System.out.println(String.format(
                    "[TIMING] AI call: prep=%.0fms, upload+inference=%dms, total=%dms, size=%dKB",
                    (uploadStart - startTime) / 1.0,
                    uploadTime,
                    totalTime,
                    imageData.length / 1024));

            return result;

        } catch (Exception e) {
            System.err.println("[GATEWAY] AI image service error: " + e.getMessage());
            return "{\"error\": \"AI image service unavailable\", \"message\": \"" + e.getMessage() + "\"}";
        }
    }

    public boolean isAvailable() {
        try {
            restTemplate.getForEntity(aiServiceBaseUrl + "/health", String.class);
            return true;
        } catch (Exception e) {
            return false;
        }
    }
}
