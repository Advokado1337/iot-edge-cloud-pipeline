package com.example.iot_edge_cloud_pipeline;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.integration.config.EnableIntegration;

@SpringBootApplication
@EnableIntegration
public class IotEdgeCloudPipelineApplication {

	public static void main(String[] args) {
		SpringApplication.run(IotEdgeCloudPipelineApplication.class, args);
	}

}
