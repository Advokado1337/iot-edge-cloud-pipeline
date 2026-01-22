import paho.mqtt.client as mqtt
import time
import random
import json

# Use callback_api_version for paho-mqtt 2.0+
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, "MultiSensorSimulator")
client.connect("localhost", 1883)

print("Publishing multiple sensor types every 5 seconds...")
print("Press Ctrl+C to stop\n")

try:
    counter = 0
    while True:
        counter += 1
        
       
        if counter % 4 == 0:
            # temperature sensor
            temp = random.uniform(20.0, 35.0)
            payload = json.dumps({"temperature": round(temp, 2), "unit": "C"})
            client.publish("sensor/temperature/device-01", payload)
            print(f"Temperature: {payload}")
            
        elif counter % 4 == 1:
            # humidity sensor
            humidity = random.uniform(40.0, 90.0)
            payload = json.dumps({"humidity": round(humidity, 2), "unit": "%"})
            client.publish("sensor/humidity/device-02", payload)
            print(f"Humidity: {payload}")
            
        elif counter % 4 == 2:
            # pressure sensor
            pressure = random.uniform(990, 1030)
            payload = json.dumps({"pressure": round(pressure, 2), "unit": "hPa"})
            client.publish("sensor/pressure/device-03", payload)
            print(f"Pressure: {payload}")
            
        else:
            # motion sensor (different structure!)
            motion = random.choice([True, False])
            payload = json.dumps({"motion": motion, "room": "lobby"})
            client.publish("sensor/motion/room-101", payload)
            print(f"Motion: {payload}")
        
        time.sleep(5)
        
except KeyboardInterrupt:
    print("\nStopped")
    client.disconnect()
