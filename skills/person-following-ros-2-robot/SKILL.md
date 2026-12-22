---
name: person-following-ros-2-robot-jetson
description: "Lab-verified JetPack 6.2.3 setup fixes (libomp5-14 for bundled ctranslate2 4.8.1 CUDA wheel, torch 2.5 nv24.08 + numpy==1.26.4 pin, watchdog_params.yaml camera_topic fix, obstacle_detection_node /scan QoS alignment, launch parameter wiring), TensorRT 10.3 FP16 yolov8n-pose build (43.53 FPS / 22.21 ms p50 @ 7.73 W in 15W mode), and +758 MB co-resident 8 GB budget for sourabhwarghane/Autonomous_Mobile_Robot on Jetson Orin Nano Super."
metadata:
  author: Robotika Magazine (https://robotikamagazine.com)
  issue: "#056"
  bench: "Jetson Orin Nano Super 8 GB (JetPack 6.2.3 L4T R36.5.2, CUDA 12.6, TensorRT 10.3.0, PyTorch 2.5.0a0+nv24.08, ROS 2 Humble)"
  license: "MIT (sourabhwarghane/Autonomous_Mobile_Robot, Faster-Whisper, Piper TTS); Apache-2.0 (ROS 2 packages); AGPL-3.0 (ultralytics)"
---

# Vector Person-Following ROS 2 AMR (`sourabhwarghane/Autonomous_Mobile_Robot`) — Jetson Orin Nano Super Playbook

> Verified on physical Jetson Orin Nano Super 8 GB (`JetPack 6.2.3` / `L4T R36.5.2`, `CUDA 12.6`, `TensorRT 10.3.0`, `PyTorch 2.5.0a0+nv24.08`, `0 B` swap) at repo commit `b671d1e`.

## 1. Five Caught Packaging, Config & ROS 2 Traps (Fix Before Launch)

1. **Bundled `ctranslate2-4.8.1` GPU wheel requires `libomp5-14` & is CUDA-only:**
   - `Docker_image/wheels/ctranslate2_gpu/ctranslate2-4.8.1-cp310-cp310-linux_aarch64.whl` + `libctranslate2.so.4.8.1` work cleanly on JetPack 6.2.3 (`libcudnn.so.9`, `libcublas.so.12`), **except** `Docker_image/apt_packages.txt` omits `libomp5-14`, crashing import with `ImportError: libomp.so.5: cannot open shared object file: No such file or directory`.
   - It was also compiled without OpenBLAS/Ruy CPU kernels: passing `device="cpu"` fails (`ValueError` on `int8`, `RuntimeError: No SGEMM backend on CPU` on `float32`). Always pass `device="cuda"`, `compute_type="int8_float16"`.
2. **`config/watchdog_params.yaml` `stale_camera` e-stop trap:**
   - `watchdog_params.yaml` sets `camera_topic: /camera/image_raw` (`sensor_msgs/Image`), whereas `watchdog_node.py` hardcodes `Empty` on `/camera/heartbeat`. Loading the YAML immediately logs `[WATCHDOG] EMERGENCY STOP - reasons: {'stale_camera'}`. Fix `watchdog_params.yaml` to `camera_topic: /camera/heartbeat`.
3. **Three launch files never load `config/*_params.yaml`:**
   - `control.launch.py`, `perception.launch.py`, and `interaction.launch.py` omit `parameters=[...]`, running hardcoded Python defaults (leaving stale Edge-TTS keys `voice: en-US-BrianNeural` / `ffplay` in `tts_params.yaml` unused while `tts_node.py` loads `PiperVoice` `en_US-hfc_female-medium`).
4. **`/scan` QoS mismatch + `numpy>=2.0` crash:**
   - `obstacle_detection_node.py` subscribes `/scan` with `RELIABLE` QoS while `watchdog_node.py` uses `BEST_EFFORT` (`scan_qos`), dropping scans on `BEST_EFFORT` LiDAR streams (`New subscription discovered on topic '/scan', requesting incompatible QoS`). Align `obstacle_detection_node.py` to `BEST_EFFORT` (or ensure `rplidar_ros` publishes `RELIABLE`).
   - Unpinned `pip install filterpy` pulls `numpy>=2.0`, breaking Jammy `python3-scipy` in `tracking_node.py` (`ImportError: numpy.core.multiarray failed to import`). Always pin `"numpy==1.26.4"` (and `"numpy<2"` inside ROS 2 containers).
   - Unpinned `pip install ultralytics==8.4.37` overwrites JetPack `torch` with PyPI `cu130` `torch-2.14.1`: always `--force-reinstall --no-deps` NVIDIA's `torch-2.5.0a0+872d972e41.nv24.08` + `torchvision-0.20.0a0+afc54f7` + `nvidia-cusparselt-cu12==0.8.1` inside a `--system-site-packages` Python 3.10 venv.
5. **Multi-person gesture leak & cloud Q&A boundary:**
   - `detector_node.py:250` evaluates `KP_LEFT_WRIST < KP_LEFT_SHOULDER` across *every* detected person (`any_left_raised`), so bystanders can mute `/audio_enabled`. Filter to the tracked person ID if operating in crowds.
   - `llm_node.py` hard-requires `NVIDIA_API_KEY=nvapi-...` in `/workspace/.env` (`https://integrate.api.nvidia.com/v1`). For 100% offline Q&A, point `llm_node.py` at a local `llama-server` (`LFM3-VL-2B-QAD-Q4_0`, `1.43 GB` per `#018`).

## 2. Measured Jetson Orin Nano Super Benchmarks

| Subsystem & Mode | Speed / Latency | Power (`VDD_IN`) | Memory / Notes |
| --- | ---: | ---: | --- |
| **`YOLOv8n-Pose` PyTorch (`MAXN_SUPER`, `640×480`)** | `40.27 FPS` (`23.39 ms` p50, `39.61 ms` p99) | `11.51 W` avg (`12.44 W` peak) | Baseline uncompiled PyTorch GPU |
| **`YOLOv8n-Pose` TRT FP16 (`MAXN_SUPER`, `640×480`)** | `43.41 FPS` (`22.29 ms` p50, `22.58 ms` p99) | `7.77 W` avg (`7.81 W` peak) | `9.3 MB` `.engine` (`514.4 s` / `3,015 MiB` build) |
| **`YOLOv8n-Pose` TRT FP16 (`15W`, `640×480`)** | **`43.53 FPS`** (**`22.21 ms`** p50, `22.45 ms` p99) | **`7.73 W` avg** (`7.78 W` peak) | **Best mode:** `-33%` power vs PyTorch, `0` FPS loss |
| **`Faster-Whisper tiny.en` (`int8_float16` CUDA)** | `0.749 s` load · `0.623 s` cold · **`0.278 s` warm med** | — | `0.073–0.271×` RTF (`ctranslate2 4.8.1` + `libomp5-14`) |
| **`Piper TTS` (`en_US-hfc_female-medium`)** | `1.154 s` load · **`0.199–0.300 s` synth** | — | `0.074–0.086×` RTF, 100% offline |
| **All 3 Local AI Engines Co-Resident (`free -m`)** | `1.612 s` burst (`30f` pose + `1` STT + `1` TTS) | `9.00 W` avg (`9.71 W` max) | **`+758 MB`** delta (`3,810 / 7,607 MB`, **`3,524 MB` avail**, `0 MB` swap) |
| **ROS 2 Humble 5-Pkg `colcon build` + Closed-Loop** | `3.27 s` build · `1.632 s` stale-`/scan` e-stop | — | Verified Kalman ID `1`, `0.50 m/s` follow, `0.42 m` avoid (`LEFT` `0.80 rad/s`), `0.85 m` resume |

## 3. Verified Commands (Jetson Orin Nano Super)

```bash
git clone --depth 1 https://github.com/sourabhwarghane/Autonomous_Mobile_Robot.git
cd Autonomous_Mobile_Robot

# 1. Host Python 3.10 venv (inherits system TensorRT 10.3.0) + bundled ctranslate2 CUDA
sudo apt-get install -y --no-install-recommends libomp5-14
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install --no-deps Docker_image/wheels/ctranslate2_gpu/ctranslate2-4.8.1-cp310-cp310-linux_aarch64.whl
pip install faster-whisper==1.2.1 piper-tts==1.6.0 filterpy==1.4.5 "numpy==1.26.4" "ultralytics==8.4.37" onnx onnxslim "nvidia-cusparselt-cu12==0.8.1" "scipy==1.10.1"
pip install --no-deps --force-reinstall \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.5.0a0+872d972e41.nv24.08-cp310-cp310-linux_aarch64.whl \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl

# 2. Export YOLOv8n-Pose TensorRT FP16 engine once (~8.6 min, ~3 GiB RAM) and run 15W mode
sudo nvpmodel -m 0
yolo export model=yolov8n-pose.pt format=engine imgsz=640 half=True device=0

# 3. Fix watchdog_params.yaml camera_topic before ROS 2 Humble build
sed -i 's|camera_topic: /camera/image_raw|camera_topic: /camera/heartbeat|' config/watchdog_params.yaml
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-11-person-following-ros-2-robot · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-11-person-following-ros-2-robot/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
