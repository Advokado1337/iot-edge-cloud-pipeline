Test

kubectl delete deployment iot-ai-service iot-dashboard iot-gateway iot-mediamtx iot-mosquitto iot-video-ai-service -n ed5ge-rise-default

kubectl delete deployment iot-ai-service iot-dashboard iot-gateway iot-mediamtx iot-mosquitto iot-video-ai-service iot-vai-0 iot-vai-1 iot-vai-2 iot-vai-3 -n ed5ge-rise-default

kubectl delete deployment iot-vai-0 iot-vai-1 iot-vai-2 iot-vai-3

# delete pairs

rm -rf /usecase-shared/eval/slot-0/\*

# then on the cluster

kubectl apply -f k8s/

kubectl apply -f k8s/mosquitto.yaml -f k8s/mediamtx.yaml -f k8s/gateway.yaml -f k8s/dashboard.yaml -f k8s/video-ai-service.yaml

kubectl apply -f k8s/mediamtx.yaml -f k8s/dashboard.yaml -f k8s/video-ai-service.yaml

# edge apply on edge

kubectl --kubeconfig=/usecase-shared/edge-ltu.yaml apply -f k8s/mediamtx.yaml -f k8s/dashboard.yaml -f k8s/video-ai-service.yaml -n ed5ge-rise-default

kubectl --kubeconfig=/usecase-shared/edge-ltu.yaml delete deployment iot-ai-service iot-dashboard iot-gateway iot-mediamtx iot-mosquitto iot-video-ai-service iot-vai-0 iot-vai-1 iot-vai-2 iot-vai-3 -n ed5ge-rise-default

kubectl --kubeconfig=/usecase-shared/edge-ltu.yaml get pods -n ed5ge-rise-default

kubectl --kubeconfig=/usecase-shared/edge-ltu.yaml exec -it -n ed5ge-rise-default iot-vai-0-6f944bd6c7-6hdcw -- bash
cd /data/eval

rm -rf /data/eval/exp-10/run-1/\*

rm -rf \*

kubectl --kubeconfig=/usecase-shared/edge-ltu.yaml cp ed5ge-rise-default/iot-vai-0-6f944bd6c7-6hdcw :/data/eval/exp-18/run-1 /usecase-shared/eval/exp-18/run-1

# edge rtsp

ssh -L 8554:127.0.0.1:8554 edge-ai-ICE -N
kubectl --kubeconfig=/usecase-shared/edge-ltu.yaml -n ed5ge-rise-default port-forward svc/iot-mediamtx 8554:8554

# edge dashboard

ssh -L 8081:127.0.0.1:8081 edge-ai-ICE -N
kubectl --kubeconfig=/usecase-shared/edge-ltu.yaml -n ed5ge-rise-default port-forward svc/iot-dashboard 8081:80

# enter debug pod

kubectl -n ed5ge-rise-default exec -it iot-video-ai-debug -- bash

# rebuild and push t

docker build -t registry.ice.ri.se/dtse-agvan-thesis/dashboard:latest ./dashboard
docker push registry.ice.ri.se/dtse-agvan-thesis/dashboard:latest

# rebuild and push gateway

docker build -t registry.ice.ri.se/dtse-agvan-thesis/gateway:latest -f Dockerfile .
docker push registry.ice.ri.se/dtse-agvan-thesis/gateway:latest

# rebuild and push video-ai-service (NEW test service)

# build base image once (or when requirements/system deps change)

docker build -t registry.ice.ri.se/dtse-agvan-thesis/video-ai-base:gpu -f video-ai-service/Dockerfile.gpu.base ./video-ai-service
docker push registry.ice.ri.se/dtse-agvan-thesis/video-ai-base:gpu

# fast rebuilds for app-only changes keep in mind the tag :xxx

docker build -t registry.ice.ri.se/dtse-agvan-thesis/video-ai-service:gpu -f video-ai-service/Dockerfile.gpu ./video-ai-service
docker push registry.ice.ri.se/dtse-agvan-thesis/video-ai-service:gpu

# GStreamer probe (debug only)

docker build -t registry.ice.ri.se/dtse-agvan-thesis/video-gst-test:latest -f video-ai-service/Dockerfile.gsttest ./video-ai-service
docker push registry.ice.ri.se/dtse-agvan-thesis/video-gst-test:latest

# dont forget to git pull/pushh

kubectl -n ed5ge-rise-default port-forward svc/iot-dashboard 8081:80

# no interaction tunnel remove -N for interactive terminal

# on local setup

# dashboard

ssh -L 8081:127.0.0.1:8081 edge-ai-ICE -N
kubectl -n ed5ge-rise-default port-forward svc/iot-dashboard 8081:80

# RTSP

ssh -L 8554:127.0.0.1:8554 edge-ai-ICE -N
kubectl -n ed5ge-rise-default port-forward svc/iot-mediamtx 8554:8554

<!-- # webRTC

ssh -L 8889:127.0.0.1:8889 edge-ai-ICE -N
kubectl -n ed5ge-rise-default port-forward svc/iot-mediamtx 8889:8889 -->

# Camera 1 — PowerShell, using default ffmpeg on PATH (single-line) a

```powershell
ffmpeg -f dshow -i "video=USB2.0 HD UVC WebCam" -r 15 -s 640x360 -c:v libx264 -preset ultrafast -tune zerolatency -b:v 1M -g 15 -pix_fmt yuv420p -f rtsp -rtsp_transport tcp "rtsp://localhost:8554/drone"
```

# Camera 1.1 16 buffer 30fps

```powershell
ffmpeg -f dshow -rtbufsize 16M -i "video=USB2.0 HD UVC WebCam" -vf "scale=640:360,fps=30" -c:v libx264 -preset ultrafast -tune zerolatency -b:v 1M -g 15 -pix_fmt yuv420p -f rtsp -rtsp_transport tcp "rtsp://127.0.0.1:8554/drone"

```

# Camera 2 — PowerShell, explicit ffmpeg path

```powershell
& "C:\\path\\to\\ffmpeg.exe" -loglevel error -f dshow -i "video=USB2.0 HD UVC WebCam" -r 15 -s 640x360 -c:v libx264 -preset ultrafast -tune zerolatency -b:v 1M -g 15 -pix_fmt yuv420p -f rtsp -rtsp_transport tcp "rtsp://localhost:8554/drone"
```

# Camera 3 — PowerShell multi-line (backtick continuation)

```powershell
& "C:\\path\\to\\ffmpeg.exe" -f dshow -i "video=USB2.0 HD UVC WebCam" `
	-r 15 -s 640x360 `
	-c:v libx264 -preset ultrafast -tune zerolatency -b:v 1M -g 15 -pix_fmt yuv420p `
	-f rtsp -rtsp_transport tcp "rtsp://localhost:8554/drone"
```
