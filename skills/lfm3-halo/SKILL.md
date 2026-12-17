---
name: lfm3-vl-2b-strix-halo-vulkan
description: Zero-compile production playbook for deploying Liquid AI's ungated sub-1 GB LFM3-VL-2B offline vision & native MP4 video model on AMD Strix Halo (128 GB unified memory, Radeon 8060S Vulkan RADV GFX1151) or any Vulkan/CPU Linux host using isolated llama.cpp b13171+, avoiding the preinstalled build-9413 'unknown architecture lfm3' crash, unlocking dense schematic OCR via --image-max-tokens 4096 (+49 ms), and maintaining co-residency beside live 120B servers.
license: MIT
metadata:
  source: https://robotikamagazine.com/issues/2026-12-12-lab-lfm3-halo
  issue: "017"
  tested_on: "AMD Ryzen AI MAX+ 395 Strix Halo (128 GB LPDDR5-8000, Radeon 8060S RADV GFX1151 Vulkan) · llama.cpp b13171 · LiquidAI/LFM3-VL-2B-GGUF"
---

# Liquid AI LFM3-VL-2B on AMD Strix Halo (Vulkan RADV) — Production Playbook

Use this skill whenever deploying **[LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF)** for offline photo OCR, spatial scene grounding, or native `--video` MP4 understanding on **AMD Strix Halo (Radeon 8060S `gfx1151`)**, any Linux Vulkan GPU, or Zen 5 CPU-only hosts — without compiling from source or disturbing existing ROCm / `llama-server` services.

---

## 1. Verified Benchmarks & Co-Residency Envelope (AMD Strix Halo 128 GB)

Measured across 3-pass `llama-bench` sweeps and `llama-mtmd-cli` runs while a live **120B MoE `llama-server`** held `69.6 GiB` of the `120.0 GiB` Radeon 8060S GTT pool (`:8080/health` stayed `{"status":"ok"}` throughout):

| Checkpoint | Weights + Projector | Backend | Prefill (`pp512` / `pp2048`) | Decode (`tg128`) | Notes |
| --- | ---: | --- | ---: | ---: | --- |
| **`QAD-Q4_0` (Default)** | `993 MiB` + `362 MiB` | **Radeon 8060S Vulkan** | **4,705.7 / 4,649.6 tok/s** (`-1.2%`) | **156.44 tok/s** | **+53% faster than `Q8_0`; `246 MiB` CPU RSS** |
| `QAD-Q4_0` | `993 MiB` + `362 MiB` | Zen 5 16-Core CPU (`-ngl 0`) | 3,217.6 / 2,920.6 tok/s | 81.46 tok/s | Zero GPU required |
| `Q8_0` | `1.71 GiB` + `362 MiB` | Radeon 8060S Vulkan | 4,391.5 / 4,207.9 tok/s | 101.96 tok/s | Heavier bandwidth tier; does NOT fix 2B PCB port errors |
| `Q8_0` | `1.71 GiB` + `362 MiB` | Zen 5 16-Core CPU (`-ngl 0`) | 2,965.2 / 2,458.6 tok/s | 58.50 tok/s | CPU baseline |

- **Measured Multimodal Wall Times (`QAD-Q4_0` + `mmproj-F16` on Vulkan):**
  - Native 7-second NASA/JPL MP4 (`768×432`, 7 frames @ 1 fps): **`60–65 ms/frame`** (`~0.43 s` vision compute), **`3.27–3.56 s`** cold wall.
  - Dense `1753×1240` Arduino schematic (`--image-max-tokens 4096`): **`508 ms`** encode (`+49 ms` over default `2,116`), **`3.98 s`** cold wall.
  - Real `1280×855` Raspberry Pi 4 macro PCB: **`209 ms`** encode, **`3.72 s`** cold wall (`4/4` 1 mm silkscreen OCR).
  - *Orbital Gate 15* split-flap board: **`276 ms`** encode, **`2.17 s`** cold wall (`100%` verbatim).
  - *Apollo 11* `1024×1024` spatial plate: **`199 ms`** encode, **`1.80 s`** cold wall (`100%` L/R hand disambiguation).

---

## 2. Zero-Compile 5-Second Install (Avoids the Build-9413 Crash)

> **Critical Gate:** LFM3 uses a new `lfm3` GGUF architecture requiring **`llama.cpp b12088+`** (verified on **`b13171`**). Older distro binaries (e.g., Debian `/usr/bin/llama-cli` build `9413`) fail immediately with `unknown model architecture: 'lfm3'`. Extract prebuilt Vulkan binaries into an isolated directory so production `/usr/bin/llama-server` stays untouched.

```bash
# 1. Extract prebuilt llama.cpp b13171 Ubuntu Vulkan x64 into an isolated lab folder
mkdir -p ~/lfm3-lab/bin ~/lfm3-lab/models && cd ~/lfm3-lab
curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-vulkan-x64.tar.gz \
  | tar -xz -C ./bin --strip-components=1

# 2. Download ungated QAD-Q4_0 (993 MiB) + F16 vision projector (362 MiB)
curl -fsSL -o models/LFM3-VL-2B-QAD-Q4_0.gguf \
  https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/LFM3-VL-2B-QAD-Q4_0.gguf
curl -fsSL -o models/mmproj-LFM3-VL-2B-F16.gguf \
  https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/mmproj-LFM3-VL-2B-F16.gguf
```

*(On NVIDIA Blackwell RTX 5090 / `sm_120`, swap the tarball for `llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz` and pull `LFM3-VL-2B-NVFP4.gguf` (`1.28 GB`) + `mmproj-LFM3-VL-2B-F16.gguf`.)*

---

## 3. Verified Inference Commands (CLI + Persistent HTTP Sidecar)

### A. Dense Schematics, Tables & Fine-Print OCR (`--image-max-tokens 4096` MANDATORY)

Default `llama-mtmd-cli` caps vision tokens at `2,116`, causing micro-text slips (`40mA → 46mA`, scrambled `SDA/SCL`). Always raise to **`4096`** (`+49 ms` cost on Halo):

```bash
LD_LIBRARY_PATH=~/lfm3-lab/bin ~/lfm3-lab/bin/llama-mtmd-cli \
  -m ~/lfm3-lab/models/LFM3-VL-2B-QAD-Q4_0.gguf \
  --mmproj ~/lfm3-lab/models/mmproj-LFM3-VL-2B-F16.gguf \
  -ngl 99 --image-max-tokens 4096 \
  --temp 0.1 --top-k 50 --top-p 1.0 --min-p 0.0 --repeat-penalty 1.1 \
  --image schematic.png \
  -p "Read the exact electrical limits and pin labels printed on this diagram."
```

### B. Native MP4 Video Ingestion (`--video`, Zero Manual Frame Splitting)

```bash
LD_LIBRARY_PATH=~/lfm3-lab/bin ~/lfm3-lab/bin/llama-mtmd-cli \
  -m ~/lfm3-lab/models/LFM3-VL-2B-QAD-Q4_0.gguf \
  --mmproj ~/lfm3-lab/models/mmproj-LFM3-VL-2B-F16.gguf \
  -ngl 99 --temp 0.1 --top-k 50 --top-p 1.0 --min-p 0.0 --repeat-penalty 1.1 \
  --video clip.mp4 \
  -p "Describe chronologically what happens across this clip in 4 concise sentences."
```

### C. Always-On OpenAI-Compatible Sidecar Server (Co-Resident Beside Main LLM)

```bash
LD_LIBRARY_PATH=~/lfm3-lab/bin ~/lfm3-lab/bin/llama-server \
  -m ~/lfm3-lab/models/LFM3-VL-2B-QAD-Q4_0.gguf \
  --mmproj ~/lfm3-lab/models/mmproj-LFM3-VL-2B-F16.gguf \
  --host 127.0.0.1 --port 8091 -ngl 99 -c 8192 --image-max-tokens 4096
```

*(Multi-frame still syntax: pass comma-separated paths `--image frame1.jpg,frame2.jpg`; repeating `--image` flags is deprecated in `b13171+`.)*

---

## 4. Production Guardrails & Honest 2B Limits

1. **Quantization pick:** Default to **`QAD-Q4_0` + `mmproj-F16`** (`~1.35 GiB`). Quantization-Aware Distillation retains foreground OCR while beating `Q8_0` by `+53%` decode speed (`156.4` vs `102.0 tok/s`).
2. **Where LFM3-VL-2B excels:** Scene & cleanroom narration, chronological MP4 action tracking, left/right spatial grounding (`199 ms`), bold/split-flap signage (`276 ms`), and `1 mm` silkscreen ID OCR (`209 ms`).
3. **Where NOT to rely on unverified 2B outputs:**
   - **Physical PCB connector classification & pin counting:** Even `Q8_0` miscounted a 40-pin RPi4 GPIO strip as 24-pin and confused stacked USB-A with USB-C/micro-HDMI despite `4/4` exact silkscreen OCR.
   - **Ultra-small blurry timestamps (`< 10 px`):** Misread `19:29` as `10:23` on compressed NASA CCTV overlays.
   - **Wide multi-column schematic row tracing:** Even at `4,096` tokens, tracing Pin `#11` across stacked columns drifted four rows down (`PD7/PD6/PD5` instead of `PB3/OC2A/MOSI`). Always crop tightly or validate pin mappings programmatically.
4. **Targeting `$249` NVIDIA Jetson Orin Nano Super instead?** Follow Issue `#018`'s companion skill (`lfm3-vl-2b-jetson-orin-nano-super`) for the `-j3` `sm_87` build cap, static ARM64 FFmpeg 7+ fix, `mmproj-F16` rule, and `MAXN SUPER` (`+61%`).
