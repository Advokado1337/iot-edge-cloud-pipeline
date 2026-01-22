from flask import Flask, request, jsonify
import random
from datetime import datetime

app = Flask(__name__)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "service": "Mock AI Inference"})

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
