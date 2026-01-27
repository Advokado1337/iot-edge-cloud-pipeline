#!/bin/bash

set -e

echo "Deploying IoT Edge Cloud Pipeline to Kubernetes..."

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Configuration
NAMESPACE="ed5ge-rise-default"
REGISTRY="registry.ice.ri.se/dtse-agvan-thesis"
TAG="latest"

echo -e "${BLUE}Deployment Configuration:${NC}"
echo "Namespace: ${NAMESPACE}"
echo "Registry: ${REGISTRY}"
echo "Tag: ${TAG}"
echo ""

# Check namespace
check_namespace() {
    if ! kubectl get namespace ${NAMESPACE} >/dev/null 2>&1; then
        echo -e "${YELLOW}Creating namespace ${NAMESPACE}...${NC}"
        kubectl apply -f k8s/namespace.yaml
    else
        echo -e "${GREEN}Namespace ${NAMESPACE} exists${NC}"
    fi
}

# Check GPU nodes
check_gpu_nodes() {
    echo -e "${YELLOW}Checking for nvidia-gtx-2080ti nodes...${NC}"
    GPU_NODES=$(kubectl get nodes -l accelerator=nvidia-gtx-2080ti --no-headers 2>/dev/null | wc -l)
    if [ "$GPU_NODES" -eq 0 ]; then
        echo -e "${YELLOW}No nvidia-gtx-2080ti nodes found${NC}"
    else
        echo -e "${GREEN}Found ${GPU_NODES} GPU node(s)${NC}"
    fi
}

# Build and push images
build_and_push_images() {
    echo -e "${BLUE}Building Docker images...${NC}"

    # Build gateway
    echo -e "${YELLOW}Building gateway...${NC}"
    docker build -t ${REGISTRY}/gateway:${TAG} -f Dockerfile .

    # Build AI service (GPU version)
    echo -e "${YELLOW}Building ai-service (GPU)...${NC}"
    docker build -t ${REGISTRY}/ai-service:gpu -f mock-ai-service/Dockerfile.gpu mock-ai-service/

    # Build dashboard
    echo -e "${YELLOW}Building dashboard...${NC}"
    docker build -t ${REGISTRY}/dashboard:${TAG} -f dashboard/Dockerfile dashboard/

    echo -e "${GREEN}All images built${NC}"

    # Push to Harbor
    echo -e "${BLUE}Pushing images to Harbor...${NC}"
    docker push ${REGISTRY}/gateway:${TAG}
    docker push ${REGISTRY}/ai-service:gpu
    docker push ${REGISTRY}/dashboard:${TAG}

    echo -e "${GREEN}All images pushed to Harbor${NC}"
}

# Deploy to Kubernetes
deploy_to_k8s() {
    echo -e "${BLUE}Deploying to Kubernetes...${NC}"

    kubectl apply -f k8s/namespace.yaml
    kubectl apply -f k8s/mosquitto.yaml
    kubectl apply -f k8s/mediamtx.yaml
    kubectl apply -f k8s/ai-service.yaml
    kubectl apply -f k8s/gateway.yaml
    kubectl apply -f k8s/dashboard.yaml

    echo -e "${GREEN}All services deployed${NC}"
}

# Wait for deployments
wait_for_deployments() {
    echo -e "${BLUE}Waiting for deployments...${NC}"

    kubectl wait --for=condition=available --timeout=300s deployment/iot-mosquitto -n ${NAMESPACE}
    kubectl wait --for=condition=available --timeout=300s deployment/iot-mediamtx -n ${NAMESPACE}
    kubectl wait --for=condition=available --timeout=600s deployment/iot-ai-service -n ${NAMESPACE}
    kubectl wait --for=condition=available --timeout=300s deployment/iot-gateway -n ${NAMESPACE}
    kubectl wait --for=condition=available --timeout=300s deployment/iot-dashboard -n ${NAMESPACE}

    echo -e "${GREEN}All deployments ready${NC}"
}

# Display status
display_status() {
    echo -e "${BLUE}Deployment Status:${NC}"
    echo ""
    kubectl get pods -n ${NAMESPACE}
    echo ""
    kubectl get svc -n ${NAMESPACE}
    echo ""
    kubectl get ingress -n ${NAMESPACE}
}

# Main
main() {
    check_namespace
    check_gpu_nodes
    echo ""
    
    build_and_push_images
    echo ""
    
    deploy_to_k8s
    echo ""
    
    wait_for_deployments
    echo ""
    
    display_status
    echo ""
    
    echo -e "${GREEN}Deployment completed!${NC}"
    echo -e "${BLUE}Access: https://iot-pipeline.edge-lul.dtse.se${NC}"
}

# Check kubectl
if ! command -v kubectl &> /dev/null; then
    echo -e "${RED}kubectl not found${NC}"
    exit 1
fi

main
