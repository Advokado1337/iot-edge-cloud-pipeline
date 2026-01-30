Test

kubectl delete deployment iot-ai-service iot-dashboard iot-gateway iot-mediamtx iot-mosquitto -n ed5ge-rise-default

# rebuild and push

docker build -t registry.ice.ri.se/dtse-agvan-thesis/dashboard:latest ./dashboard
docker push registry.ice.ri.se/dtse-agvan-thesis/dashboard:latest

#

docker build -t registry.ice.ri.se/dtse-agvan-thesis/gateway:latest -f Dockerfile .
docker push registry.ice.ri.se/dtse-agvan-thesis/gateway:latest

# then on the cluster

kubectl apply -f k8s/

# dont forget to git pull/pushh

#

kubectl -n ed5ge-rise-default port-forward svc/iot-dashboard 8081:80

# no interaction tunnel remove -N for interactive terminal

# on local setup

# dashboard

ssh -L 8081:127.0.0.1:8081 edge-ai-ICE -N
kubectl -n ed5ge-rise-default port-forward svc/iot-dashboard 8081:80

# RTSP

ssh -L 8554:127.0.0.1:8554 edge-ai-ICE -N
kubectl -n ed5ge-rise-default port-forward svc/iot-mediamtx 8554:8554

# camera 1

ffmpeg -f dshow -i video="USB2.0 HD UVC WebCam" -r 15 -s 640x360 `  -c:v libx264 -preset ultrafast -tune zerolatency -b:v 1M`
-f rtsp -rtsp_transport tcp rtsp://localhost:8554/drone

# camera 2

& "C:\Users\Agvan\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin\ffmpeg.exe" `

> > -loglevel error `  -f dshow -i video="USB2.0 HD UVC WebCam"`
> > -c:v libx264 -preset ultrafast -tune zerolatency -b:v 2M `
> > -f rtsp -rtsp_transport tcp rtsp://localhost:8554/drone

# camera 3

ffmpeg -f dshow -i video="USB2.0 HD UVC WebCam" -r 15 -s 640x360 `  -c:v libx264 -preset ultrafast -tune zerolatency -b:v 1M -g 15 -pix_fmt yuv420p`
-f rtsp -rtsp_transport tcp rtsp://localhost:8554/drone
