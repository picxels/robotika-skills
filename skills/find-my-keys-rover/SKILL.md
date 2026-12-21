---
name: find-my-keys-rover-jetson
description: "Lab-verified JetPack 6.2.3 setup fixes (dangling .venv removal, ultralytics/CLIP install, cp310 MuJoCo exclusion), TensorRT 10.3 FP16 Arm B2 build & timing-cache commands (59.97 ms med / 106.08 ms p90 @ 7.23 W), 8 GB VLM co-residency guardrails (LFM3-VL-2B --reasoning-budget 0 vs Qwen2.5-VL-3B GGUF OOM), and ROS 2 Humble tf2 0.25.24 + CycloneDDS containment rules for eldolor/physical-ai-rover on Jetson Orin Nano Super."
metadata:
  author: Robotika Magazine (https://robotikamagazine.com)
  issue: "#052"
  bench: "Jetson Orin Nano Super 8 GB (JetPack 6.2.3 L4T R36.5.2, CUDA 12.6, TensorRT 10.3.0, PyTorch 2.8.0)"
  license: "AGPL-3.0-only (eldolor/physical-ai-rover + ultralytics YOLOE-11s-seg); MIT (OpenAI CLIP RN50); Apache-2.0 (Qwen2.5-VL-3B)"
---

# Find-My-Keys Rover (`eldolor/physical-ai-rover`) — Jetson Orin Nano Super Lab Playbook

> Verified on physical Jetson Orin Nano Super 8 GB (`JetPack 6.2.3` / `L4T R36.5.2`, `CUDA 12.6`, `TensorRT 10.3.0`, `PyTorch 2.8.0`, `0 B` swap) at repo commit `c4393958`.

## 1. Mandatory JetPack 6.2.3 Setup Fixes (Before `tools/jetson/setup.sh`)

Three packaging traps break a clean `git clone` on JetPack 6.2.x:

1. **Committed dangling `.venv` symlink (`Errno 17: File exists`):** The repository tracks `.venv -> /home/user/physical-ai-rover/.venv`. `[ -d .venv ]` evaluates false while `python3.10 -m venv .venv` crashes. Always run `rm -f .venv` first.
2. **Missing `clip` tokenizer (`brain/text_encoder.py:170`):** `setup.sh` downloads `yoloe-11s-seg.pt` (`26.5 MB`) and `mobileclip_blt.ts` (`572 MB`), then crashes with `ModuleNotFoundError: No module named 'clip'`. Install `ultralytics/CLIP` plus `ftfy regex` manually.
3. **Python 3.10 vs `requirements-mujoco.txt`:** JetPack 6 CUDA `torch==2.8.0` wheels exist only for `cp310`, whereas `requirements-mujoco.txt` pins `mujoco==4.1.0` (`Requires-Python >= 3.11`). Do **not** install `requirements-mujoco.txt` in the Jetson `.venv`; run `sim/mujoco_body/` on a Python 3.11+ workstation.

```bash
git clone --depth 1 https://github.com/eldolor/physical-ai-rover.git
cd physical-ai-rover
rm -f .venv
bash tools/jetson/setup.sh || true
. .venv/bin/activate
pip install -q --no-deps git+https://github.com/ultralytics/CLIP.git
pip install -q ftfy regex

# Symlink system TensorRT 10.3.0 bindings and export deps for Arm B1/B2
SP=.venv/lib/python3.10/site-packages
for d in tensorrt tensorrt-10.3.0.dist-info tensorrt_lean tensorrt_dispatch; do
  ln -sfn /usr/lib/python3.10/dist-packages/$d "$SP/$d"
done
pip install -q "onnx>=1.12,<1.18" "onnxslim>=0.1.71" -c /tmp/jetson-constraints.txt
```

## 2. Measured Perception Performance (`YOLOE-11s-seg + CLIP RN50`, `640 px`)

| Power Mode | Arm | Median | p90 | Mean | YOLOE Infer | CLIP GPU/CPU | `MemAvailable` Δ | Power (Avg/Peak) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `15W` (`nvpmodel -m 0`) | `A` (PyTorch CUDA) | `89.34 ms` | `298.09 ms` (FAIL >250ms) | `139.10 ms` | `43.86 ms` | `13.08 / 3.56 ms` | `-1,196.4 MB` | `7.62 / 10.83 W` |
| `15W` (`nvpmodel -m 0`) | `B1` (TRT FP16 + PIL) | `58.37 ms` | `142.13 ms` | `72.40 ms` | `22.43 ms` | `4.42 / 4.62 ms` | `-641.8 MB` | `7.24 / 8.80 W` |
| `15W` (`nvpmodel -m 0`) | **`B2` (TRT FP16 + GPU crop)** | **`59.97 ms`** | **`106.08 ms`** | **`66.05 ms`** | `22.46 ms` | `4.17 / 1.48 ms` | **`-367.4 MB`** | **`7.23 / 8.05 W`** |
| `25W` (`nvpmodel -m 1`) | `B2` (TRT FP16 + GPU crop) | `58.23 ms` | `105.69 ms` | `65.44 ms` | `22.48 ms` | `4.17 / 1.47 ms` | `-76.2 MB` | `6.99 / 8.01 W` |
| `MAXN_SUPER` (`-m 2`) | `B2` (TRT FP16 + GPU crop) | `59.12 ms` | `105.98 ms` | `65.91 ms` | `22.45 ms` | `4.16 / 1.50 ms` | `-142.8 MB` | `7.50 / 8.25 W` |

- **TRT Timing Cache:** First `YOLOE-11s-seg` target build takes `535.5 s` (`+13.6 s` ONNX); subsequent targets reusing `~/.cache/vision-picar/trt/timing.cache` drop `29.3×` to **`17.6–20.7 s`** (`CLIP RN50` visual tower takes `175.4 s` once).
- **Occluded Small Target Limitation:** On `tv_remote.jpg` (hand-occluded slim black remote), both PyTorch `Arm A` and TRT `Arm B2` returned `absent` (`80.5 ms`); `Qwen2.5-VL-3B` rescued it (`[323, 170, 395, 213]` in `756x504` `smart_resize` coordinates).

## 3. 8 GB Unified Memory Co-Residency & Local VLM Guardrails

With `robot.server` (`:8000`) + `control.brain_server` (`:8001`) + `Arm B2` TRT `YOLOE + CLIP` loaded (`3,327.1 MB` `MemAvailable` remaining, `0 B` swap):

- **`Qwen2.5-VL-3B-Instruct-Q4_K_M` + `mmproj-F16.gguf` (`3.1 GiB`) FAILS co-resident:**
  - `-ngl 99` leaves `62.2 MB` `MemAvailable` and crashes with `HTTP 500` (`ggml_backend_cuda_buffer_type_alloc_buffer: allocating 480.50 MiB on device 0: cudaMalloc failed: out of memory`).
  - `--no-mmproj-offload` drops to `44.0 MB` `MemAvailable` and triggers Linux OOM-kill (`Remote end closed connection`).
  - Standalone `Qwen2.5-VL-3B` (`--image-max-tokens 512`) scored **`6/6` (`100%`)** in `2,813.9 ms` med (`15W`) / `1,906.8 ms` (`MAXN_SUPER`). Use `service/local_vlm/`'s TensorRT Edge-LLM INT4 systemd unit (`edgellm_identity.cpp`, built outside git) for isolated 3B confirmation, and always scale `bbox_2d` through `brain/local_vlm.py`'s `model_size()` (`PATCH=28`).
- **`LFM3-VL-2B-QAD-Q4_0` + `mmproj-F16` (`1.43 GB`) fits co-resident (`1,023.1 MB` min free, `0 B` swap):**
  - **CRITICAL FLAG:** Must pass `--reasoning-budget 0` to `llama-server`; without it, `max_tokens=64` exhausts tokens inside thinking and returns `""` empty JSON.
  - Speed: `2,117.8 ms` med / `3,123.6 ms` p90 (`15W`), `1,439.9 ms` med / `2,110.8 ms` p90 (`MAXN_SUPER`).
  - Accuracy: `4/6` (`66.7%`) — rescued `tv_remote.jpg`, but hallucinated `red backpack` on `bin.jpg` and a red sweater in `ultralytics_bus.jpg`.

## 4. Simulator, Safety Veto, ROS 2 Container & Licensing

- **Live Sim (`robot.server` + `control.brain_server`):** Found `red backpack` in `scaled_house` in `37.0 s` (`61` steps, `12.6 m`, `0` cloud calls, `recorder_ms` `p50: 0.016 ms`, `~40 MB` RAM). `POST /stop` immediately latches `cancelled_by: "stop"` and rejects AI commands; duplicate `/mission/start` returns `409 Conflict`.
- **ROS 2 Humble Container (`service/slam/Dockerfile`):** Builds `tf2` / `tf2_ros` `0.25.24` (`404b7224`, fixing `0.25.23` ABBA deadlock), `slam_toolbox` (`1729c0fe`, `restamp_tf` fix), and sets `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`.
- **Automated Suite:** `pytest` on Jetson ARM64 passed `9,807`, failed `11`, skipped `176`, xfailed `5` (`634` Playwright errors when Chromium browser binary is not installed via `playwright install`).
- **Legal (`AGPL-3.0-only`):** `eldolor/physical-ai-rover` and `ultralytics` (`YOLOE-11s-seg`) are `AGPL-3.0-only`.
- **Hardware BOM (`docs/hardware/JETSON-BOM.md`):** Exact chassis/sensor bundle is **Waveshare `UGV Rover PT Jetson Orin ROS2 Kit Acce` (`SKU 29227`)** (`https://www.waveshare.com/ugv-rover-pt-jetson-orin-ros2-kit.htm?sku=29227` — includes 6-wheel chassis, ESP32 ROS Driver w/ `660` pulses/rev encoders, D500 360° LiDAR, OAK-D Lite, 2-DOF Pan-Tilt 5 MP camera, 3S UPS + 12.6 V charger; excludes Jetson board). Requires **3× flat-top unprotected `65 mm` `18650` cells** (`Molicel P26A` `35 A`; protected `~69 mm` button-top cells do not fit) and day-1 USB/UART `115200` serial verification.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-11-find-my-keys-rover · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-11-find-my-keys-rover/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
