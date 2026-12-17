---
name: anyflow2-4step-video-audio-rtx5090
description: Bench-verified deployment playbook for NVIDIA AnyFlow 2.0 (Apache-2.0 4-step 128-basis continuous-horizon distillation) on a 32 GB RTX 5090 workstation or RunPod CUDA 13 pod — covering ComfyUI >= v0.47.0, the 34.0 GB unpruned int8 ConvRot base discovery (saving 32.3 GB vs. 66.3 GB BF16 docs), dodging the 21 GB pruned nodes.py:151 crash, exact SamplerCustom / SigmaShift parameters, single-tenant VRAM gating, and 100% Apache-2.0 Wan 2.1 14B / FLUX.1-Dev Diffusers paths.
license: MIT
metadata:
  source: https://robotikamagazine.com/issues/2026-12-11-lab-anyflow2
  issue: "012"
  tested_on: "NVIDIA RTX 5090 (32 GB VRAM, 125 GB system RAM, PyTorch 2.14.1+cu130) · ComfyUI v0.47.0 · NVlabs/AnyFlow@anyflow2-comfyui (commit 31a2830)"
---

# NVIDIA AnyFlow 2.0 (Apache-2.0 4-Step Video + Audio) — Production Playbook

Use this skill whenever deploying **[NVlabs/AnyFlow 2.0](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui)** (`arXiv:2612.05524`) on a **32 GB NVIDIA RTX 5090** (or 80 GB H100) for 4-step joint video+stereo-audio generation (`T2VA` / `Ref2VA`) or 100% open Apache-2.0 4-step **`Wan 2.1 T2V 14B`** / **`FLUX.1-Dev`** distillation.

---

## 1. Verified RTX 5090 Benchmarks (26-Clip Automated Suite · `124` Frames @ `24 fps`)

All 26 completed clips (`5.17 s`, matched seed `42`) passed automated `ffprobe` / `ffmpeg` verification (`blackdetect`, `freezedetect`, and `ebur128` stereo loudness) with zero black frames or freezes:

| Test Arm | Steps | Base Checkpoint | Warm `864×480` | Warm `1344×768` | Speedup | Peak VRAM |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Arm A: Baseline (No LoRA) | 20 | Pruned int8 (`21 GB`) | `43.0 s` | `128.1 s` | `1.0×` | `~26 GB` |
| Arm B: Vendor 4-Step Turbo | 4 | Pruned int8 (`21 GB`) | `17.7 s` | `36.8 s` | `2.4× – 3.5×` | `~26 GB` |
| **Arm C: NVIDIA AnyFlow 2.0 (Apache-2.0)** | **4** | **Unpruned int8 (`34.0 GB`)** | **`16.9 s`** | **`37.1 s`** | **`2.5× – 3.5×`** | **`~26 GB`** |
| **Arm D: AnyFlow 2.0 Ref2VA (Cold 768p)** | **4** | **Unpruned Ref2VA int8 (`34.0 GB`)** | — | **`119.1 s` (cold)** | — | **`~26 GB`** |
| Arm E: Vendor Ref2VA Turbo (Cold 768p) | 4 | Pruned Ref2VA int8 | — | `111.0 s` (cold) | — | `~26 GB` |

- **Live Apache-2.0 Open-Weight Verification (`Diffusers 0.42.1` on RTX 5090):**
  - `FLUX.1-Dev` (`1024×1344`, `312` patched LoRA tensors, `24.0 GB` peak VRAM): `16.47 s` (28-step) → **`1.56 s`** (2-step, `10.55×`), **`2.74 s`** (4-step sweet spot, **`6.01×`**), **`5.32 s`** (8-step, `3.09×`); `1024×1024`: `12.49 s` → **`2.12 s`** (`5.90×`).
  - `Wan 2.1 T2V 14B` (`832×480` × `81 frames @ 16 fps`, `401/401` LoRA pairs merged in-place into `128`-basis head, `shift=10.0`, `final_step_size_scale=0.3`, `CFG = 1.0`): **`4` forward passes total** (`10×` fewer passes than 20-step `CFG 5.0`, `24.38 GB` peak VRAM with split GPU/CPU block offloading).
- **Why Peak VRAM Stays Identical (`~26 GB`):** `AnyFlow2LoraLoader` implements a `128`-basis continuous-horizon output head without expanding head weights `128×` in memory — contracting triangular raw-time coefficients `c` directly into the LoRA `B`-matrix on the fly: `W_eff = (sum_i c_i) * W_base + (sum_i c_i * B_i) @ A`.

---

## 2. Exact ComfyUI `>= v0.47.0` Setup on 32 GB RTX 5090 (34 GB Unpruned Int8 Path)

> **Critical Guardrail #1 (NEVER download the `21 GB` pruned checkpoint):** `AnyFlow2LoraLoader` performs strict structural matching across all `364` target weights at `nodes.py:151`. Pruned checkpoints abort immediately before step 1 with `N modules found no weight in this model`. Always pull the **`34.0 GB` unpruned int8 ConvRot base** (`-32.3 GB` vs. upstream `66.3 GB` BF16 docs).

```bash
# 1. Isolated ComfyUI >= v0.47.0 (v0.45.0 lacks native MiniMax-H3 primitives!)
git clone https://github.com/comfyanonymous/ComfyUI.git /workspace/ComfyUI
cd /workspace/ComfyUI && git checkout v0.47.0
pip install -r requirements.txt

# 2. Install NVlabs AnyFlow 2.0 ComfyUI node (Apache-2.0)
git clone -b anyflow2-comfyui --single-branch https://github.com/NVlabs/AnyFlow.git \
  /workspace/ComfyUI/custom_nodes/AnyFlow2

# 3. Download Apache-2.0 AnyFlow 2.0 4-step checkpoints (2.78 GB each, ungated; loaded with safe_load=True)
pip install -U huggingface_hub
hf download dc-ai/AnyFlow2-LoRA-Collections \
  H3-T2VA-33B/AnyFlow2-H3-T2VA-33B-4step.pt \
  H3-T2VA-33B/inference.yml \
  --local-dir /workspace/ComfyUI/models/loras

# Optional Ref2VA LoRA (character/prop continuity):
# hf download dc-ai/AnyFlow2-LoRA-Collections \
#   H3-Ref2VA-33B/AnyFlow2-H3-Ref2VA-33B-4step.pt \
#   --local-dir /workspace/ComfyUI/models/loras

# 4. Download the UNPRUNED 34.0 GB int8 ConvRot base + verified quantized companions
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir /workspace/ComfyUI/models

# 5. Launch ComfyUI and load custom_nodes/AnyFlow2/workflows/anyflow2_t2va.json
#    (On tight 32-48 GB host RAM pods, add: --cache-ram --disable-pinned-memory)
python main.py --listen 0.0.0.0 --port 8188
```

### Exact Verified Graph Parameters (`anyflow2_t2va.json` & `anyflow2_ref2va.json`)
- **Sampler:** `SamplerCustom` with **`euler`**, **`4` steps**, **`cfg = 1.0`**
- **Sigma shift:** `MiniMaxH3SigmaShift` (`shift_video = 12.0`, `shift_audio = 3.0`)
- **Schedule:** `AnyFlow2Sigmas` (`mode = t2va` → `final_step_size_scale = 0.5`; `mode = ref2va` → `0.6`)
- **Clip spec:** `124` frames @ `24 fps` (`5.17 s`), `864×480` (draft, `16.9 s`) or `1344×768` (HD, `37.1 s`)

---

## 3. 100% Apache-2.0 Open Stack (Zero Community License Restrictions)

Separate the speedup license (**AnyFlow 2.0 = Apache-2.0**) from the base model license (**MiniMax H3 = Community License with regional terms**). For a 100% permissive stack from top to bottom, run AnyFlow 2.0's official Apache-2.0 4-step LoRAs for **`FLUX.1-Dev`** (`1.27 GB`) or **`Wan 2.1 T2V 14B`** (`2.46 GB`, `81 frames` @ `16 fps`, `832×480`):

```bash
git clone --filter=blob:none --sparse --single-branch --branch main --depth 1 \
  https://github.com/NVlabs/AnyFlow.git /workspace/AnyFlow
cd /workspace/AnyFlow && git sparse-checkout set AnyFlow2.0 && cd AnyFlow2.0

pip install "diffusers==0.42.1" "peft==0.20.0" "transformers==5.14.1" \
  "accelerate==1.10.0" "einops==0.8.1" "omegaconf==2.3.0" av ftfy sentencepiece

hf download dc-ai/AnyFlow2-LoRA-Collections \
  FLUX.1-Dev/AnyFlow2-FLUX.1-Dev-4step.pt \
  Wan2.1-T2V-14B/AnyFlow2-Wan2.1-T2V-14B-4step.pt \
  --local-dir experiments/pretrained_models/AnyFlow2-LoRA-Collections

# After downloading matching Diffusers base into experiments/pretrained_models/:
python demo.py task=flux1_t2i save_dir=results/demo
python demo.py task=wan_t2v save_dir=results/demo
```

---

## 4. Production Operations Guardrails

1. **Single-tenant GPU gating (mandatory at `~26 GB` VRAM):** Never share an RTX 5090 with background ComfyUI queues during 33B video DiT runs. Polling `/queue` once before launch is unsafe if an automated worker submits mid-step (caused immediate VRAM OOM and `< 12 GiB` host RAM dip during our 82-minute suite).
2. **Disk & RAM budgets:** Reserve **`80 GB+`** disk for a single T2VA workflow (`36.8 GB` weights + ComfyUI/venv) or **`100 GB+`** for the full T2VA + Ref2VA suite (`77.4 GB` weights), plus **`64+ GB` host RAM** (use `--cache-ram --disable-pinned-memory` on `32–48 GB` pods).
3. **Security verified:** Although `.pt` checkpoints are used rather than `.safetensors`, `AnyFlow2LoraLoader` loads via `comfy.utils.load_torch_file(path, safe_load=True)` (`weights_only=True` in Diffusers `demo.py`), blocking arbitrary pickle execution.
