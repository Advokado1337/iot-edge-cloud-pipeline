Test

kubectl delete deployment iot-ai-service iot-dashboard iot-gateway iot-mediamtx iot-mosquitto -n ed5ge-rise-default

# rebuild and push

docker build -t registry.ice.ri.se/dtse-agvan-thesis/dashboard:latest ./dashboard
docker push registry.ice.ri.se/dtse-agvan-thesis/dashboard:latest

# then on the cluster

kubectl apply -f k8s/

# dont forget to git pull/pushh
