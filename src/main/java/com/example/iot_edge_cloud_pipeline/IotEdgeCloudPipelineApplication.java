package com.example.iot_edge_cloud_pipeline;

import com.example.iot_edge_cloud_pipeline.service.VideoStreamService;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.integration.config.EnableIntegration;

@SpringBootApplication
@EnableIntegration
public class IotEdgeCloudPipelineApplication {

	private final VideoStreamService videoStreamService;

	public IotEdgeCloudPipelineApplication(VideoStreamService videoStreamService) {
		this.videoStreamService = videoStreamService;
	}

	public static void main(String[] args) {
		SpringApplication.run(IotEdgeCloudPipelineApplication.class, args);
	}

	@EventListener(ApplicationReadyEvent.class)
	public void startVideoStream() {
		System.out.println("===========================================");
		System.out.println("IoT Edge-to-Cloud Gateway STARTED");
		System.out.println("===========================================");
		System.out.println("MQTT Listener: Active on sensor/#");
		System.out.println("Video Stream: Starting...");
		System.out.println("===========================================");

		videoStreamService.start();
	}

}
