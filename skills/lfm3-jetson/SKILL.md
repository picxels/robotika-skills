---
name: lfm3-vl-2b-jetson-orin-nano-super
description: Bench-verified edge robotics deployment playbook for Liquid AI's free 993 MiB LFM3-VL-2B offline vision & native MP4 video AI on a physical $249 NVIDIA Jetson Orin Nano Super (8 GB unified RAM) across both JetPack 6.2.3 (CUDA 12.6, native sm_87 -j3 compile, static ARM64 FFmpeg 7+ fix for ffprobe 4.4 stream_side_data crashes) and JetPack 7.2+ (Ubuntu 24.04 prebuilt CUDA 13), including MAXN SUPER (+61% zero-reboot boost) and the mmproj-F16 vs Q8_0 stall rule.
license: MIT
metadata:
  source: https://robotikamagazine.com/issues/2026-12-12-lab-lfm3-jetson
  issue: "018"
  tested_on: "NVIDIA Jetson Orin Nano Super Developer Kit ($249, 8 GB / 7.4 GiB usable, 100×79 mm) · JetPack 6.2.3 (L4T R36.5.2, CUDA 12.6.68) · llama.cpp b13171 (sm_87)"
---

# Liquid AI LFM3-VL-2B on `$249` Jetson Orin Nano Super — Production Edge Playbook

Use this skill whenever compiling, tuning, or deploying **[LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF)** for offline camera OCR, spatial grounding, or native `--video` MP4 ingestion on a physical **NVIDIA Jetson Orin Nano Super (8 GB unified memory, `sm_87`)**.

---

## 1. Verified 3-Mode Power, Thermal & Throughput Envelope (`JetPack 6.2.3`)

Measured at `500 ms` `tegrastats` intervals with `llama.cpp b13171` (`sm_87` CUDA) and `LFM3-VL-2B`:

| Power Profile | Live Command (Zero Reboot) | Clocks (GPU / EMC / CPU) | `QAD-Q4_0` (`pp2048` / `tg128`) | `Q8_0` (`pp2048` / `tg128`) | Peak `VDD_IN` (Avg) | Peak Temp |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **15W (Battery Saver)** | `sudo nvpmodel -m 0` | `612 / 2,133 / 1.50 GHz` | `1,172.1 / 37.91 tok/s` | `1,218.1 / 25.98 tok/s` | `12.40 W` | `55.1 °C` |
| **25W (Balanced)** | `sudo nvpmodel -m 1` | `918 / 3,199 / 1.34 GHz` | `1,730.9 / 55.99 tok/s` (`+48%`) | `1,811.2 / 38.88 tok/s` | `19.39 W` (`15.9 W`) | `58.9 °C` |
| **`MAXN SUPER` (Default)** | **`sudo nvpmodel -m 2`** | **`1,020 / 3,199 / 1.73 GHz`** | **`1,886.0 / 60.91 tok/s` (`+61%`)** | **`1,976.0 / 42.01 tok/s` (`+62%`)** | **`21.28 W` (`17.5 W`)** | **`62.9 °C`** |
| ARM64 CPU-only (`-ngl 0`) | 15W (`6× Cortex-A78AE`) | — | `333.9 / 16.28 tok/s` | `323.1 / 12.90 tok/s` | — | — |

- **8 GB Unified RAM Headroom:** Idle `5.9 GiB` free out of `7.4 GiB` usable; combined **`QAD-Q4_0` (`993 MiB`) + `mmproj-F16` (`362 MiB`) = `1.35 GiB`** → **`5.2+ GiB` remains free** for ROS 2, stereo/LiDAR drivers, and MAVLink/motor loops.
- **Live Multimodal Timings (`MAXN SUPER`):**
  - Native 7-second NASA/JPL MP4 (`768×432`, 7 frames @ 1 fps): **`156–160 ms/frame`** (`~6.3 FPS`), `8.45 s` cold wall, **`18.4 W` peak / `55.2 °C`**.
  - *Apollo 11* `1024×1024` spatial grounding plate: **`815 ms`** encode, `7.34 s` cold wall (`100%` L/R hand disambiguation).
  - *Orbital Gate 15* split-flap board OCR: **`1,196 ms`** encode, `8.14 s` cold wall (`100%` verbatim 4/4 lines).

---

## 2. Branch First: Detect Your JetPack Release (`cat /etc/nv_tegra_release`)

```bash
cat /etc/nv_tegra_release
```

- **`R36.x` (JetPack 6.2.x · Ubuntu 22.04 · CUDA 12.6):** Follow **Section 3A** (native `sm_87` `-j3` compile + static ARM64 FFmpeg 7+).
- **`R39.2+` (JetPack 7.2+ · Ubuntu 24.04 · CUDA 13):** Follow **Section 3B** (prebuilt CUDA 13 ARM64 tarball + stock `apt install ffmpeg` 6.1.1 — zero compile).

---

## 3A. JetPack `6.2.x` (`R36.x` · CUDA 12.6) Verified Build & Video Fix

```bash
# 0. Unlock MAXN SUPER first so the compile runs faster (zero reboot)
sudo nvpmodel -m 2

# 1. Download ungated QAD-Q4_0 (993 MiB) + F16 mmproj (362 MiB — NEVER use mmproj-Q8_0!)
mkdir -p ~/lfm3-jetson/models ~/lfm3-jetson/ffmpeg-static && cd ~/lfm3-jetson
curl -fsSL -o models/LFM3-VL-2B-QAD-Q4_0.gguf \
  https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/LFM3-VL-2B-QAD-Q4_0.gguf
curl -fsSL -o models/mmproj-LFM3-VL-2B-F16.gguf \
  https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/mmproj-LFM3-VL-2B-F16.gguf

# 2. Compile llama.cpp b13171 natively for Orin sm_87
#    CRITICAL: Cap strictly at -j3! Each nvcc ggml-cuda unit takes 1-1.5 GB RAM (-j6 OOMs on 8 GB).
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git
export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S llama.cpp -B llama.cpp/build \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=ON
nice -n 10 cmake --build llama.cpp/build --target llama-bench llama-mtmd-cli llama-server -j3

# 3. Install static ARM64 FFmpeg 7+ (MANDATORY fix for Ubuntu 22.04 ffprobe 4.4.2 crash!)
#    Ubuntu 22.04 apt ffmpeg fails --video with: "No match for section 'stream_side_data'"
URL=$(curl -fsSL https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest \
  | grep -o 'https://[^"]*master-latest-linuxarm64-gpl\.tar\.xz' | head -n 1)
curl -fsSL "$URL" | tar -xJ -C ~/lfm3-jetson/ffmpeg-static --strip-components=1

# 4. Run native MP4 video or camera still inference
export PATH="$HOME/lfm3-jetson/ffmpeg-static/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/lfm3-jetson/llama.cpp/build/bin:/usr/local/cuda/lib64"
~/lfm3-jetson/llama.cpp/build/bin/llama-mtmd-cli \
  -m ~/lfm3-jetson/models/LFM3-VL-2B-QAD-Q4_0.gguf \
  --mmproj ~/lfm3-jetson/models/mmproj-LFM3-VL-2B-F16.gguf \
  -ngl 99 --temp 0.1 --top-k 50 --top-p 1.0 --min-p 0.0 --repeat-penalty 1.1 \
  --video clip.mp4 -p "Describe what this robotics clip shows in 2 concise sentences."
```

*(Note: At `-j3`, `4.6–4.8 GiB` RAM remains free across all 212 `.cu` files; compile finishes in ~53 min at 15W or faster in MAXN SUPER, and the resulting binary survives JetPack `6.2 → 6.2.3` OTA upgrades with zero recompile.)*

---

## 3B. JetPack `7.2+` (`R39.2` · Ubuntu 24.04 · CUDA 13) Zero-Compile Path

```bash
mkdir -p ~/lfm3-jp7/bin ~/lfm3-jp7/models && cd ~/lfm3-jp7
curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-cuda-13.5-arm64.tar.gz \
  | tar -xz -C ./bin --strip-components=1
sudo apt-get update && sudo apt-get install -y ffmpeg   # FFmpeg 6.1.1 works natively on Ubuntu 24.04
```

---

## 4. Four Non-Negotiable Edge Guardrails

1. **NEVER swap `mmproj-F16` (`362 MiB`) for `mmproj-Q8_0` (`194 MiB`) on 8 GB Orin:** `mmproj-F16` encoded OCR **10% faster** (`665 ms` vs `733 ms`) and `1024×1024` spatial plates **14% faster** (`919 ms` vs `1,047 ms`), while `mmproj-Q8_0` triggered a one-time **`36.7 s` cold-init stall** (`42.15 s` vs `10.55 s`).
2. **Multi-frame CLI syntax without FFmpeg:** If capturing camera frames via OpenCV/GStreamer, pass comma-separated paths: `--image frame1.jpg,frame2.jpg` (repeating `--image` is deprecated). Add `--image-max-tokens 4096` for dense schematics/small OCR.
3. **Clean `/etc/apt/sources.list.d/` before any `r36.4 → r36.5` OTA upgrade:** Disable stray desktop `x86_64` CUDA `.list` files (e.g., `cuda-ubuntu2204-x86_64.list`) before `sudo apt dist-upgrade` so desktop `all`-arch packages never collide with Tegra CUDA `12.6`.
4. **Power mode selection:** Use `sudo nvpmodel -m 2` (`MAXN SUPER`, `21.3 W` peak / `62.9 °C`, `60.9 tok/s`) on 19 V wall supplies or rovers; switch to `sudo nvpmodel -m 0` (`15W`, `12.4 W` peak, `37.9 tok/s`) on tight drone/micro-rover battery packs.
