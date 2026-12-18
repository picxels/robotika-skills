---
name: yolov8n-s3x-jetson-tensorrt10
description: Export, build, and run NamsanMan/edge-far-pedestrian-mot v0.3.0 (YOLOv8n + S3x / S3x-v2 4-stride tiny-pedestrian detector) natively on NVIDIA Jetson Orin Nano Super with zero-PyTorch TensorRT 10.3 FP16, timing cache (360s -> 16s rebuilds), 2x2 tiling + Box Guard, threshold calibration, and 3-layer licensing guardrails.
---

# YOLOv8n + S3x / S3x-v2 (`edge-far-pedestrian-mot`) — Jetson Orin Nano Super TensorRT 10.3 Skill

Use this skill whenever an agent or robotics developer needs a **sub-2.3 ms edge tiny-pedestrian detector** (`stride 4×8` horizontal P3 neck refinement on `YOLOv8n`, zero custom TensorRT plugins) for **night thermal search-and-rescue drones**, **elevated perimeter/driveway security cameras**, or **low-power (`6.4–7.2 W`) roadside crosswalk counters** running on **NVIDIA Jetson Orin Nano Super (8 GB · JetPack 6.2.3 · TensorRT 10.3)**.

## 1. Decision Gate & 3-Layer Legal Wall (READ FIRST)

- **Three-Layer License Wall:**
  - **Code & Base Detector (`AGPL-3.0-only`):** Both `NamsanMan/edge-far-pedestrian-mot` (`v0.3.0`) and `Ultralytics YOLOv8n` are **`AGPL-3.0-only`**. Commercial closed-source or network-service deployment requires open-sourcing derivatives or obtaining a commercial Ultralytics Enterprise license.
  - **Released `MOT17` Weights (`CC BY-NC-SA 3.0`):** Strictly **NON-COMMERCIAL** — never ship commercially.
  - **Released `DSEC` Weights (Unlicensed Labels):** `DSEC-Detection` labels state **NO redistribution or commercial license** — never redistribute derivative weights without permission.
  - **Released `HIT-UAV` Thermal Data (`CC BY 4.0`):** Clean open thermal dataset license (model/code remain under `AGPL-3.0-only`).
- **Best Fit:** Treat **`S3x`** as a **4-stride architecture edit (`yolov8n_s3x.yaml`) to fine-tune on your own camera or thermal dataset**, NOT as a plug-and-play zero-shot street checkpoint.
- **Hardware Fit (Measured Real Bench Telemetry):**
  - **Jetson Orin Nano Super (`8 GB`, JetPack `6.2.3`, CUDA `12.6.68`, TensorRT `10.3.0.30`, `sm_87`):**
    - **`15W` Mode (`nvpmodel -m 0`):** `Plain 416×320` = **`2.95 ms`** (`338 qps`, `9.1 W`) · **`S3x 416×320`** = **`3.31 ms`** (`302 qps`, `9.6 W`, within `0.05 ms` of author's `3.26 ms`) · `S3x-v2` = `3.30 ms` (`303 qps`, `9.6 W`) · `S3x MOT17 416×256` = `2.78 ms` (`359 qps`, `9.2 W`).
    - **`MAXN_SUPER` Mode (`nvpmodel -m 2`):** `Plain 416×320` = **`2.03 ms`** (`491 qps`, `11.8 W`) · **`S3x / S3x-v2 416×320`** = **`2.29 ms`** (`436 qps`, `12.6 W`, **`+44.4%` faster** than `15W` for `+3.0 W`) · `S3x MOT17 416×256` = **`1.89 ms`** (`527 qps`, `12.1 W`).
    - **Full Live End-to-End Video Pipeline (Pure-Python TRT 10.3 + OpenCV Decode + NMS + Linear `SimpleByteTrack`):** **`70.1 FPS`** (`14.4 ms`, `6.40 W`) on `640×512` thermal drone feeds; **`54.7–64.9 FPS`** on single-frame `1080p` streets; **`21.4 FPS`** (`46.7 ms`, `6.49 W`) on `1080p` `2×2` overlapping tiles (`4 × 992×572`). Leaves **`4.4–4.8 GiB` unified RAM free** (`0 B` swap).
  - **NVIDIA Desktop/Cloud GPUs (`RTX 4090 / 5090`):** Compiles identical ONNX/TensorRT graph (`<0.5 ms` FP16) for high-channel multi-stream servers or fast fine-tuning (`<15 min` on custom camera datasets).

## 2. Six Mandatory Bench-Verified Guardrails

1. **Pin `ultralytics==8.3.170` During Training & ONNX Export:** `yolov8n_s3x.yaml` hardcodes exact Ultralytics module layer indices; upgrading Ultralytics breaks neck layer indexing or silently alters fusion topology. Export with `deploy/jetson/export_onnx.py` (`opset 17`) and verify `max|ort - torch| < 1e-3` (measured `<= 8.54e-4`).
2. **Always Share `--timingCacheFile` Across Jetson `trtexec` Builds (`360 s → 16 s`):** Cold TensorRT 10.3 FP16 builds on Orin Nano take **`347–384 s`** (~6 minutes) per unique input shape. Passing `--timingCacheFile=engines/trt10_s3x.cache` cuts every same-graph rebuild (`S3x-v2`, `HIT-UAV S3x`, retrained weights) to **`16–17 s` (`22.5×` faster)**.
3. **Use TensorRT 10.3 `execute_async_v3` + `set_tensor_address` (Zero PyTorch on Jetson):** JetPack 6.2's TensorRT 10.3 removed `execute_v2` / legacy `bindings`. Run pure Python `tensorrt` + `ctypes` (`/usr/local/cuda/lib64/libcudart.so.12`) to skip `~3 GB` of JetPack PyTorch and keep `4.8 GiB` unified RAM free for co-resident tools (`LFM3-1.7B`, ROS 2).
4. **Never Drop Released `DSEC` / `MOT17` Weights Zero-Shot onto Arbitrary City Webcams:** `DSEC` (`6` Swiss epochs) went blind on snowy night Brașov (`0.02 det/f`), while `MOT17` (`7` clips) hallucinated `1,898` upstairs dark-window boxes in Brașov, `543` car-lane ghosts on Abbey Road, and `712` giant boxes in Dublin — losing `4×` to `Stock COCO YOLOv8n 416` (`17.14` vs `4.25` clean `obs/f`). Always fine-tune `yolov8n_s3x.yaml` on your target camera, and ignore untrained `MOT17` output classes `1..7` (decode **class `0` only**).
5. **Calibrate Confidence Threshold Per Validation Split & Tighten NMS (`iou_thr=0.50–0.55`):** Small-validation checkpoints output uncalibrated raw scores (`HIT-UAV` fold `recA` calibrated at `Plain=0.430` vs `S3x=0.154`, while fold `recB` flipped to `0.057` vs `0.306`). `HIT-UAV 60m` wins across **every** threshold (`+33.9%` cal, `+14.7%` `@0.25`, `+17.6%` `@0.40`), whereas `70m` (`+10.7%`) and `130m` (`+9.6%`) rely on the fold split and invert at matched `0.25`/`0.40`. At low thresholds (`0.154`), tighten NMS from `0.65` to `0.50–0.55` to suppress `1.8%` overlapping duplicate boxes.
6. **Skip `S3x-v2` as a Default Upgrade & Add `Box Guard` on Elevated `2×2` Tiled Feeds:** On eye-level NYC walking footage, `S3x-v2` traded away mid-range recall (`0.87 -> 0.62/f`) and posted the lowest total detections (`1.93/f`) and tracks (`11` vs `15` vs `17`). On elevated wide `1080p` cameras (`Shinjuku`), untiled `MOT17 S3x` regressed (`0.95 -> 0.26/f`); use `2×2` overlapping tiles (`21.4 FPS @ 6.49 W`) paired with **`Box Guard` (`bw <= img_w * 0.12`, `bh <= img_h * 0.28` — NEVER multiply `bh` by `img_w`!)** to block giant traffic-lane ghosts and lift clean pedestrian tracks **`2.17×`** (`1,244 -> 2,699`).

## 3. Verified Export, Build & Pure-TRT 10.3 Commands

```bash
# Step 1 — Export verified FP32 ONNX (pin ultralytics==8.3.170!)
git clone https://github.com/NamsanMan/edge-far-pedestrian-mot.git
cd edge-far-pedestrian-mot && git checkout v0.3.0
python3 -m venv .venv && source .venv/bin/activate
pip install "ultralytics==8.3.170" onnx onnxruntime

gh release download v0.3.0 -R NamsanMan/edge-far-pedestrian-mot \
  -p "yolov8n_s3x_hituav-recA_416x320_s0.pt" -D weights/

python deploy/jetson/export_onnx.py \
  --weights weights/yolov8n_s3x_hituav-recA_416x320_s0.pt \
  --imgsz 320 416 --opset 17 \
  --out onnx/v8n_s3x_hituav_320x416.onnx

# Step 2 — Compile Jetson Orin Nano Super TRT 10.3 FP16 engine with timing cache
sudo nvpmodel -m 2 && sudo jetson_clocks   # MAXN_SUPER (2.29 ms S3x)
/usr/src/tensorrt/bin/trtexec \
  --onnx=onnx/v8n_s3x_hituav_320x416.onnx \
  --saveEngine=engines/v8n_s3x_hituav_320x416_fp16.engine \
  --timingCacheFile=engines/trt10_s3x.cache \
  --fp16 --memPoolSize=workspace:1024MiB --avgRuns=200 --duration=10
```

## 4. Reference Sources

- Upstream Repo & Release `v0.3.0`: https://github.com/NamsanMan/edge-far-pedestrian-mot
- Thermal Drone Dataset (`HIT-UAV`, `CC BY 4.0`): https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset
- Robotika Magazine Issue #042 Bench Report: https://robotikamagazine.com/issues/2026-12-18-lab-yolov8n-s3x-jetson
