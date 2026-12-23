---
name: jetbot-on-orin-nano
description: "Lab-verified JetPack 6.2.3 (L4T R36.5.2) fixes, torch2trt 0.5.0 FP16 benchmarks (334-364 FPS ResNet18 @ 8.4 W, 0.000732 max diff), YOLO26n/YOLO26s/YOLOv8n TensorRT FP16 export pins (60.3-66.5 FPS @ 15W), 8 GB co-residency (3,433 MB free, 0 B swap), and 5 container bug patches for moatazsawi/jetbot-orin on Jetson Orin Nano Super."
metadata:
  author: Robotika Magazine (https://robotikamagazine.com)
  issue: "#057"
  bench: "Jetson Orin Nano Super 8 GB (JetPack 6.2.3 L4T R36.5.2, CUDA 12.6, TensorRT 10.3.0, PyTorch 2.8.0, Docker moatazsawi/jetbot-orin-ml:36.4.0)"
  license: "MIT (moatazsawi/jetbot-orin, torch2trt, SparkFun qwiic); AGPL-3.0 (bundled ultralytics 8.4.16 & yolo26n/yolo26s/yolov8n weights)"
---

# JetBot on Jetson Orin Nano (`moatazsawi/jetbot-orin`) — JetPack 6.2.3 Playbook

> Verified on physical Jetson Orin Nano Super 8 GB (`JetPack 6.2.3` / `L4T R36.5.2`, `CUDA 12.6`, `TensorRT 10.3.0`, `PyTorch 2.8.0`, `0 B` swap) at repo commit `31dd65b` with `moatazsawi/jetbot-orin-ml:36.4.0` (`8.20 GB`) & `moatazsawi/jetbot-orin-display:36.4.0` (`0.20 GB`).

## 1. Five Caught Docker, TensorRT & Camera Traps (Fix Before Launch)

1. **`scripts/run-ml.sh` hardcodes `--device /dev/video0 --device /dev/video1`:**
   - Fails immediately (`docker: Error response from daemon: error gathering device information while adding custom device "/dev/video0": no such file or directory`) if testing notebooks before connecting a CSI/USB camera. Build `--device` flags conditionally (`[ -e "$d" ]`).
   - Always keep `--privileged` (or bind `/proc/device-tree/model`): SparkFun `qwiic_i2c/linux_i2c.py` maps `"Jetson Orin Nano": 7` (`/dev/i2c-7`) only when `/proc/device-tree/model` is readable; without `--privileged`, it falls back to `"Raspberry Pi"` (`/dev/i2c-1`) and fails (`Error: Failed to connect to I2C bus 1`).
2. **`torch2trt 0.5.0` installs at container boot & crashes if reusing one tensor:**
   - `moatazsawi/jetbot-orin-ml:36.4.0` omits `torch2trt` from the baked filesystem and installs it via `Cmd` (`/tmp/sources/install_torch2trt.sh`, `6 s`) on every `--rm` startup. If overriding `--entrypoint /bin/bash`, run `bash /tmp/sources/install_torch2trt.sh` first.
   - Calling `torch2trt()` twice in the same Python kernel with the same input tensor variable crashes TensorRT `10.3.0` (`[TRT] [E] INetworkDefinition::addConvolutionNd: Error Code 3: API Usage Error (Parameter check failed, condition: containsTensor(inputTensor))` → `AttributeError: 'NoneType' object has no attribute 'stride_nd'`). Always pass a fresh `torch.zeros((1, 3, 224, 224), device='cuda', dtype=torch.float16)` per conversion.
3. **YOLO TensorRT export fails without `onnx` — and unpinned `pip install` breaks `cv2`:**
   - Stock `ultralytics 8.4.16` ships without `onnx`, throwing `ModuleNotFoundError: No module named 'onnx'` and failing AutoUpdate on `ERROR: Could not find a version that satisfies the requirement onnxruntime-gpu` (no aarch64 PyPI wheel).
   - Running unpinned `pip install onnx onnxslim` silently upgrades `numpy 1.26.1 -> 2.2.6` and `protobuf 4.25.8 -> 7.37.1`, immediately breaking system `cv2` (`ImportError: numpy.core.multiarray failed to import`) and `tensorflow 2.16.1+nv24.8`.
   - Fix inside the container: `pip install -q "onnx==1.17.0" "onnxslim>=0.1.71" "numpy==1.26.1" "protobuf==4.25.8"`.
4. **`moatazsawi/jetbot-orin-display:36.4.0` restart loop without physical OLED:**
   - Without a Qwiic OLED at `0x3C`/`0x3D`, `/usr/local/lib/python3.12/dist-packages/oled_stats.py:394` hits `else: break` and exits `0`, causing `scripts/run-display.sh` (`--restart=always`) to restart the container endlessly. Do not launch `run-display.sh` until the OLED is wired.
5. **`OpenCvGstCamera.start()` / `.restart()` Python 3.10 `isAlive()` crash:**
   - `/usr/local/lib/python3.10/dist-packages/jetbot-0.4.3-py3.10.egg/jetbot/camera/opencv_gst_camera.py:55` calls `self.thread.isAlive()`, which was removed in Python 3.9+ (`AttributeError: 'Thread' object has no attribute 'isAlive'`). Patch to `self.thread.is_alive()` if calling `camera.restart()`.

## 2. Measured Jetson Orin Nano Super Benchmarks

| Model & Pipeline | `MAXN_SUPER` FPS (p50) | `MAXN_SUPER` Draw | `15W` FPS (p50) | `15W` Draw | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`AlexNet` PyTorch FP32 (`224×224`)** | `153.76 FPS` (`6.24 ms`) | `12.39 W` | `135.92 FPS` (`7.32 ms`) | `11.58 W` | `live_demo.ipynb` / `live_demo_YOLO.ipynb` |
| **`ResNet18` PyTorch FP16 (`224×224`)** | `118.59 FPS` (`8.33 ms`) | `11.32 W` | `103.14 FPS` (`9.55 ms`) | `10.02 W` | `live_demo_resnet18.ipynb` |
| **`ResNet18 torch2trt` FP16 (Collision)** | **`334.04 FPS`** (`2.98 ms`) | **`8.39 W`** | **`335.54 FPS`** (`2.97 ms`) | **`8.41 W`** | `33.37 s` build, `32.53 MB`, `0.000732` max diff |
| **`ResNet18 torch2trt` FP16 (Road XY)** | **`347.44 FPS`** (`2.97 ms`) | **`8.46 W`** | **`363.54 FPS`** (`2.95 ms`) | **`8.46 W`** | `29.81 s` build, `32.50 MB` |
| **`ResNet18` 5-Ep Train (`120` img, `bs=8`)** | **`1.023 s/ep`** | `17.42 W` | — | — | `~30.7 s` per 30-epoch run |
| **`yolo26n.pt` PyTorch (`640×640`)** | `31.40 FPS` (`31.77 ms`) | `10.78 W` | `27.41 FPS` (`36.37 ms`) | `9.84 W` | `640×480`: `32.05` / `28.08 FPS` |
| **`yolo26n` TRT FP16 (`640×640`)** | `53.51 FPS` (`18.80 ms`) | `8.00 W` | **`66.54 FPS`** (`15.18 ms`) | **`8.57 W`** | `8.04 MB` `.engine` (`400.98 s` export) |
| **`yolo26s.pt` PyTorch (`640×640`)** | `30.07 FPS` (`33.11 ms`) | `14.97 W` | `26.27 FPS` (`38.11 ms`) | `13.02 W` | `640×480`: `30.88` / `27.51 FPS` |
| **`yolo26s` TRT FP16 (`640×640`)** | `51.09 FPS` (`18.80 ms`) | `9.45 W` | **`60.25 FPS`** (`16.73 ms`) | **`10.35 W`** | `21.56 MB` `.engine` (`317.91 s` export) |
| **`yolov8n.pt` PyTorch (`640×640`)** | `40.33 FPS` (`23.87 ms`) | `11.92 W` | `37.64 FPS` (`26.50 ms`) | `11.03 W` | `640×480`: `44.76` / `40.02 FPS` |
| **`yolov8n` TRT FP16 (`640×640`)** | `53.90 FPS` (`19.05 ms`) | `8.34 W` | **`61.04 FPS`** (`15.59 ms`) | **`8.82 W`** | `9.01 MB` `.engine` (`270.80 s` export) |

- **Co-Residency (`free -m`):** Desktop idle `3,081 / 7,607 MB` → Container idle `3,495 MB` → `+ ResNet18 torch2trt` `3,515 MB` (`+20 MB`) → `+ YOLO26n TRT` `3,854 MB` (`3,473 MB` avail) → `+ YOLO26s TRT` **`3,893 MB`** (**`3,433 MB` avail**, **`0 MB` swap**).

## 3. Verified Commands (Jetson Orin Nano Super)

```bash
git clone --depth 1 https://github.com/moatazsawi/jetbot-orin.git
cd jetbot-orin
sudo docker pull moatazsawi/jetbot-orin-ml:36.4.0

# 1. Start ML container safely (skip missing /dev/video* when testing headless; keep --privileged for /dev/i2c-7)
DEV_ARGS=()
for d in /dev/video0 /dev/video1 /dev/i2c-7; do [ -e "$d" ] && DEV_ARGS+=(--device "$d"); done
sudo docker run -it --rm --runtime=nvidia --name jetbot_env --network=host --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  --privileged "${DEV_ARGS[@]}" -v /dev/bus/usb:/dev/bus/usb -v /tmp/argus_socket:/tmp/argus_socket \
  -v "$(pwd)/notebooks:/jetbot_examples/notebooks" --workdir /jetbot_examples moatazsawi/jetbot-orin-ml:36.4.0

# 2. Inside container: export YOLO26s / YOLO26n to TensorRT FP16 without breaking cv2/TensorFlow
pip install -q "onnx==1.17.0" "onnxslim>=0.1.71" "numpy==1.26.1" "protobuf==4.25.8"
yolo export model=notebooks/object_following/yolo26s.pt format=engine imgsz=640 half=True device=0

# 3. Run field notebooks in 15W battery mode (60.3-66.5 FPS YOLO TRT + 335-364 FPS ResNet18 TRT)
sudo nvpmodel -m 0
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-11-jetbot-on-orin-nano · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-11-jetbot-on-orin-nano/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
