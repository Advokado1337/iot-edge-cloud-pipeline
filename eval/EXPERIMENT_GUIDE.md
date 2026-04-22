# Experiment Guide

## Per-run checklist

1. Update `SAVE_EVAL_PATH` in `k8s/video-ai-service.yaml`
2. Clear the trial directory on the cluster
3. Apply the updated yaml and wait for steady state
4. Run the walkthrough scenario
5. Measure G2G with the latency clock dashboard
6. Copy logs from Rancher to local
7. Run `parse_logs.py` locally
8. Run `evaluate_accuracy.py` on the cluster
9. Fill in the Excel row

---

## Step 1 — Update SAVE_EVAL_PATH before each run

In `k8s/video-ai-service.yaml`, find the env section for slot 0 and update:

```yaml
- name: SAVE_EVAL_PATH
  value: "/usecase-shared/eval/exp-01/run-1"
```

Also update MODEL_PATH for the model being tested:
- Nano:   `yolo11n.pt`
- Small:  `yolo11s.pt`
- Medium: `yolo11m.pt`

Apply the updated yaml:
```bash
kubectl apply -f k8s/video-ai-service.yaml -n ed5ge-rise-default
```

Wait for the pod to restart and reach Ready state:
```bash
kubectl get pods -n ed5ge-rise-default -w
```

---

## Step 2 — Clear the trial directory before each run

Always clear before starting so leftover pairs from a previous run don't contaminate results:

```bash
rm -rf /usecase-shared/eval/exp-01/run-1/*
```

---

## Step 3 — Run the scenario and measure G2G

- Open the latency clock dashboard in the browser
- Run the walkthrough scenario (walk past camera, trigger detections)
- Note the G2G value visually from the latency clock
- Let the pipeline run for at least 2 minutes at steady state before stopping

---

## Step 4 — Copy logs from Rancher

In Rancher, go to the pod logs for `iot-vai-0`, select all output, copy and paste into:

```
eval/logs/exp-01/run-1/metrics.log
```

---

## Step 5 — Parse logs locally

```bash
python eval/parse_logs.py eval/logs/exp-01/run-1/metrics.log
```

Copy the **EXCEL PASTE — main sheet** block into the corresponding Excel row.

---

## Step 6 — Run accuracy evaluation on the cluster

```bash
python /usecase-shared/iot-edge-cloud-pipeline/eval/evaluate_accuracy.py \
    /usecase-shared/eval/exp-01/run-1
```

Results are saved to `/usecase-shared/eval/exp-01/run-1/results.json`.
Copy the `map50` value into the mAP@0.5 column in Excel.

---

## Directory structure

### Local (logs + parse output)
```
eval/logs/
  exp-01/run-1/metrics.log
  exp-01/run-2/metrics.log
  exp-01/run-3/metrics.log
  exp-02/...
```

### Cluster PVC (jpg/json pairs + results)
```
/usecase-shared/eval/
  exp-01/run-1/   ← jpg + json pairs + results.json
  exp-01/run-2/
  exp-01/run-3/
  exp-02/...
```

---

## Experiment ID reference

| Exp ID | Network    | Deployment   | Model  |
|--------|------------|--------------|--------|
| 01     | SA 5G      | Cloud        | Nano   |
| 02     | SA 5G      | Cloud        | Small  |
| 03     | SA 5G      | Cloud        | Medium |
| 04     | Public 5G  | Cloud        | Nano   |
| 05     | Public 5G  | Cloud        | Small  |
| 06     | Public 5G  | Cloud        | Medium |
| 07     | 4G         | Cloud        | Nano   |
| 08     | 4G         | Cloud        | Small  |
| 09     | 4G         | Cloud        | Medium |
| 10     | SA 5G      | Network Edge | Nano   |
| 11     | SA 5G      | Network Edge | Small  |
| 12     | SA 5G      | Network Edge | Medium |
| 13     | —          | Device Edge  | Small  |

---

## Quick command reference

```bash
# Clear trial directory (run before every trial)
rm -rf /usecase-shared/eval/exp-XX/run-X/*

# Apply updated yaml after changing SAVE_EVAL_PATH or MODEL_PATH
kubectl apply -f k8s/video-ai-service.yaml -n ed5ge-rise-default

# Watch pod restart
kubectl get pods -n ed5ge-rise-default -w

# Parse logs (run locally on Windows)
python eval/parse_logs.py eval/logs/exp-XX/run-X/metrics.log

# Run accuracy evaluation (run on cluster in tf-docker)
python /usecase-shared/iot-edge-cloud-pipeline/eval/evaluate_accuracy.py \
    /usecase-shared/eval/exp-XX/run-X

# Check how many pairs were saved
ls /usecase-shared/eval/exp-XX/run-X/*.jpg | wc -l
```
