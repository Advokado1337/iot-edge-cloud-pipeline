from flask import Flask, request, jsonify
import random
from datetime import datetime
from ultralytics import YOLO
from PIL import Image
import io
import time

app = Flask(__name__)

# Load YOLOv5 nano model (fastest, best for CPU)
print("[AI] Loading YOLOv5n object detection model...")
model = YOLO('yolov5nu.pt')  # Nano model - 10x faster than DETR on CPU
print("[AI] Model loaded successfully!")

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "service": "Mock AI Inference"})

@app.route('/predict-image', methods=['POST'])
def predict_image():
    """Handle image/video frame predictions with YOLOv5 object detection"""
    file = request.files.get('file')
    camera_id = request.form.get('camera_id', 'unknown')
    timestamp = request.form.get('timestamp', 'unknown')
    
    if not file:
        return jsonify({"error": "No file provided"}), 400
    
    try:
        start_time = time.time()
        
        # Read image
        file_bytes = file.read()
        image_size = len(file_bytes)
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        
        load_time = time.time()
        
        # Run YOLOv5 inference (much faster than DETR)
        results = model(image, verbose=False)  # verbose=False to suppress per-frame logs
        
        inference_time = time.time()
        
        # Extract detected objects
        detections = []
        detected_labels = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                label_name = result.names[cls_id]
                
                detections.append({
                    "label": label_name,
                    "confidence": round(conf, 3),
                    "bbox": [round(b, 1) for b in xyxy]  # [x_min, y_min, x_max, y_max]
                })
                detected_labels.append(label_name)
        
        process_time = time.time()
        
        result = {
            "camera_id": camera_id,
            "timestamp": timestamp,
            "detection": {
                "objects_detected": list(set(detected_labels)),  # unique labels
                "count": len(detections),
                "detections": detections  # detailed info with bboxes
            },
            "processed_at": datetime.now().isoformat(),
            "model_version": "yolov5n",
            "image_size_bytes": image_size,
            "timing": {
                "load_ms": round((load_time - start_time) * 1000, 1),
                "inference_ms": round((inference_time - load_time) * 1000, 1),
                "process_ms": round((process_time - inference_time) * 1000, 1),
                "total_ms": round((process_time - start_time) * 1000, 1)
            }
        }
        
        print(f"[AI] Detected: {detected_labels} (inference: {result['timing']['inference_ms']}ms)")
        return jsonify(result)
        
    except Exception as e:
        print(f"[AI] Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    sensor_type = data.get('sensor_type', 'unknown')
    sensor_data = data.get('data', {})
    
    print(f"AI Received: {sensor_type} -> {sensor_data}")
    
   
    if sensor_type == "temperature":
        temp = sensor_data.get('temperature', 0)
        prediction = {
            "status": "normal" if 15 < temp < 30 else "anomaly",
            "confidence": round(random.uniform(0.85, 0.99), 2),
            "predicted_next_value": round(temp + random.uniform(-1, 1), 2),
            "recommendation": "No action needed" if 15 < temp < 30 else "Check sensor or environment"
        }
    elif sensor_type == "humidity":
        humidity = sensor_data.get('humidity', 0)
        prediction = {
            "status": "normal" if 30 < humidity < 70 else "anomaly",
            "confidence": round(random.uniform(0.80, 0.95), 2),
            "risk_level": "low" if 30 < humidity < 70 else "high"
        }
    else:
        prediction = {
            "status": "processed",
            "confidence": round(random.uniform(0.70, 0.90), 2),
            "message": f"Generic processing for {sensor_type}"
        }
    
    
    result = {
        "prediction": prediction,
        "sensor_type": sensor_type,
        "processed_at": datetime.now().isoformat(),
        "model_version": "mock-v1.0"
    }
    
    print(f"AI Responding: {result}")
    return jsonify(result)

if __name__ == '__main__':
    print("Starting Mock AI Inference Service on port 5000...")
    app.run(host='0.0.0.0', port=5000, debug=True)
