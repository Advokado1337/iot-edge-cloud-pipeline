import paho.mqtt.client as mqtt
import time
import random

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, "PythonSensorTestClient")
client.connect("mosquitto", 1883)

print("Publishing sensor data every 5 seconds...")

try:
    while True:
        temp = random.uniform(20.0, 30.0)
        payload = f'{{"temperature": {temp:.2f}}}'
        
        client.publish("sensor/temperature", payload)
        print(f"Published: {payload}")
        
        time.sleep(5)
except KeyboardInterrupt:
    print("\nStopped")
    client.disconnect()
