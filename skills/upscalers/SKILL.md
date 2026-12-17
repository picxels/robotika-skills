---
name: open-upscalers-kandinsky-seedvr2
description: Production playbook for deploying and routing Kandinsky ImageSR 2.0 Q8_0 GGUF (MIT) alongside SeedVR2 3B and 7B (Apache-2.0) — isolated Python 3.12 venv, verified 1.1.1 quantization loader, persistent stdin/stdout warm worker (30.5s -> 4.1s), creativity guardrails, and SeedVR2's free +3.3 dB CIELAB color fix.
license: MIT
metadata:
  source: https://robotikamagazine.com/issues/2026-12-11-lab-upscalers
  issue: "015"
  tested_on: "NVIDIA RTX 5090 (32 GB) · 17-render Orbital Optics shootout + 2560x1536 / 5120x3072 warm-worker bench"
---

# Kandinsky ImageSR 2.0 vs. SeedVR2 3B & 7B — Production Playbook

Use this skill whenever building local or cloud AI upscaling pipelines (`1×` Enhance, `2×`, `4×`, or video restoration) with **Kandinsky ImageSR 2.0 Q8_0 GGUF** and **SeedVR2 3B / 7B**.

---

## 1. Model Routing Cheat Sheet (Measured on RTX 5090)

| Task | Pick | Critical Setting | Verified Warm Speed & VRAM |
| --- | --- | --- | --- |
| **`2×` Text, signs, UI, logos, metal & editorial portraits** | **Kandinsky ImageSR 2.0 Q8_0** | `upscale_factor=2, creativity=3–4` | `1.05–1.54 s` (`1024×1344`), `4.1 s` (`2560×1536`) · `8.8–9.2 GiB` peak |
| **`1×` Same-size photo rescue (soft / JPEG compressed)** | **Kandinsky ImageSR 2.0 Q8_0** | `upscale_factor=1, creativity=3–4` | `1.04 s` (`1024×1344`), `1.3–1.6 s` (`1280×768`) · `9.0×` sharpness gain |
| **`4×` Giant wall-poster human portraits (`2048px+`)** | **SeedVR2 7B** | `color_correction_method="lab"` | `2.92 s` (`2048×2688`, `29.59 dB` GT) / `15.4 s` (`5120×3072`) · `10.3–13.2 GiB` |
| **Fast lightweight `4.8 GB` batch stills or long video** | **SeedVR2 3B** | `color_correction_method="lab"` | `0.37–0.73 s` (`1024×1344`) / `2.4 s` (`2560×1536`) · `4.4–5.5 GiB` |
| **Short cinema video clips on 32 GB GPU** | **SeedVR2 7B** | Enable `SeedVR2TemporalChunk` (`auto`) | `-37%` temporal shimmer vs 3B (watch `28.4 GB` VRAM cap!) |

---

## 2. Kandinsky ImageSR 2.0 — Exact Isolated Install & Verified 1.1.1 Loader

### Critical Dependency Rule
**NEVER** install `kandinsky-image-sr 1.1.1` into a ComfyUI `v0.46+` virtual environment. `kandinsky-image-sr 1.1.1` strictly pins `huggingface-hub>=1.32,<2`, whereas modern ComfyUI runs `huggingface-hub 2.4–2.6+`. Always isolate Kandinsky in its own Python `3.12` venv:

```bash
uv venv --python 3.12 /opt/kandinsky-imagesr/venv
source /opt/kandinsky-imagesr/venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "huggingface-hub>=1.32,<2" diffusers transformers accelerate gguf pillow numpy
pip install git+https://github.com/kandinskylab/kandinsky-image-sr.git

# Download ungated MIT bundle (4.24 GB Q8_0 GGUF + 167 MB Diffusers VAE)
huggingface-cli download kandinskylab/Kandinsky-ImageSR-2.0-GGUF \
  --local-dir /opt/kandinsky-imagesr/bundle
```

### Critical VAE Gotcha (`167 MB` vs. `335 MB`)
Keep the bundle's Diffusers-format **`vae/diffusion_pytorch_model.safetensors` (`167 MB`)**. Do **not** swap in Black Forest Labs' single-file `ae.safetensors` (`335 MB`), even though all 244 tensors are numerically identical in `bf16` — the Diffusers pipeline expects the Diffusers folder layout.

### Exact Verified Python Loader (`kandinsky-image-sr 1.1.1`)
Note: `load_quantized_pipeline` lives in **`kandinsky_image_sr.quantization`** (not top-level!) and requires `configure_attention(..., AttentionBackend.NATIVE, device)` inside `torch.inference_mode(False), torch.no_grad()`:

```python
import numpy as np
import torch
from PIL import Image
from diffusers.models.attention_dispatch import attention_backend
from kandinsky_image_sr.attention import AttentionBackend, configure_attention
from kandinsky_image_sr.quantization import load_quantized_pipeline

device = torch.device("cuda", 0)
bundle = "/opt/kandinsky-imagesr/bundle"
weights = f"{bundle}/Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"

with torch.inference_mode(False), torch.no_grad():
    pipe = load_quantized_pipeline(bundle, weights, device)
    with attention_backend():
        configure_attention(pipe.transformer, AttentionBackend.NATIVE, device)

    arr = np.asarray(Image.open("input.png").convert("RGB"), dtype=np.float32) / 255.0
    item = torch.from_numpy(np.ascontiguousarray(arr)).movedim(-1, 0)  # [3, H, W]
    out = pipe(item, upscale_factor=2, creativity=4, output_type="pt").images[0]
    out_u8 = (out.movedim(0, -1).float().clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out_u8).save("output_2x.png")
```

---

## 3. Eliminating the 23.6s Cold-Load Penalty (Persistent Warm Worker Spec)

Loading the `4.24 GB` Q8_0 GGUF transformer onto CUDA takes **`23.56 s`** (up to `32 s` cold cache), while actual `2×` inference takes only **`1.04–4.1 s`**. Never spawn a one-shot subprocess per image. Instead, bridge ComfyUI (or any backend) to a persistent isolated worker:

1. **Zero-socket transport:** Spawn `python -I worker.py --device N --idle-s 300 --parent-pid PID` and talk strictly via single-line JSON over `stdin` / `stdout` (redirect `fd 1` to `stderr` after duplicating the protocol fd so library logs never corrupt JSON replies).
2. **Orphan-proof watchdog:** Start a daemon thread *before* importing PyTorch that checks `os.getppid() == parent_pid` and `select.poll()` for `POLLHUP`/`POLLERR` on `stdin` every `0.5 s` — calling `os.killpg(os.getpgid(0), signal.SIGKILL)` if the parent dies so GPU memory never leaks.
3. **Ordered batch arrays:** Pass image tensors via explicit `float32` `.npy` `[H, W, 3]` path arrays in JSON (never glob-sorted directories, which shuffle `1,000+` frames lexicographically).
4. **Warm idle + auto-unload:** Call `torch.cuda.empty_cache()` after each job (`4.3–5.2 GiB` warm idle footprint) and exit cleanly after `300 s` of inactivity (`IDLE_S = 300`) to release 100% of VRAM back to shared GPUs.

---

## 4. Kandinsky `creativity` Guardrails (`0–8`, 100% Deterministic)

Kandinsky ImageSR 2.0 is **100% deterministic** (re-rolling seeds produces byte-identical pixels). Control detail intensity solely with `creativity`:

| `creativity` | Measured Star-Tracker GT PSNR | Laplacian Sharpness | Verdict |
| --- | ---: | ---: | --- |
| **`0`** | **`29.87 dB`** | `458.4` | Purest archival faithfulness (`075` preserved verbatim) |
| **`3–4` (Default)** | `26.36 dB` | `1286.5` | Production editorial sweet spot (crisp foil, lenses, lashes) |
| **`8` (Avoid!)** | `21.57 dB` | `4122.7` | **Over-crunches metal & mutates fine numerals (`075 → 076`)** |

---

## 5. SeedVR2 3B & 7B — Verified ComfyUI Graph & Mandatory `"lab"` Fix

Download ungated Apache-2.0 weights from `Comfy-Org/SeedVR2`:
- `diffusion_models/seedvr2_3b_int8_convrot.safetensors` (`3.22 GB`) or `seedvr2_7b_int8_convrot.safetensors` (`7.76 GB`)
- `vae/seedvr2_ema_vae_fp16.safetensors` (`0.47 GB`)

### Exact Node Chain (ComfyUI `v0.46+`)
1. `LoadImage` → `ResizeImageMaskNode` (`resize_type="scale by multiplier"`, `resize_type.multiplier=2.0` or `4.0`, `scale_method="lanczos"`)
2. `SeedVR2Preprocess` (`resized_images`) → `VAEEncodeTiled` (`tile_size=512, overlap=128, temporal_size=64, temporal_overlap=8`)
3. `UNETLoader` (`seedvr2_7b_int8_convrot.safetensors`, `weight_dtype="default"`) + `SeedVR2Conditioning` (`model`, `vae_conditioning`)
4. `KSampler` (`steps=1, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0`)
5. `VAEDecodeTiled` (`512, 128, 64, 8`) → **`SeedVR2PostProcessing`**

### Mandatory Color-Cast Fix (`+2.14` to `+3.27 dB` Free!)
ComfyUI's bundled SeedVR2 blueprint defaults `SeedVR2PostProcessing.color_correction_method` to **`"none"`**, which washes white surfaces warm-yellow (`+11.7` sat on 3B, `+8.3` on 7B). **Always set `color_correction_method = "lab"`:**
- **SeedVR2 3B (`2×`):** `23.28 → 26.55 dB` (**`+3.27 dB`**), sat delta `+11.7 → +0.6`, `0.00 s` extra compute.
- **SeedVR2 7B (`2×`):** `26.14 → 28.28 dB` (**`+2.14 dB`**), sat delta `+8.3 → 0.0` exact.

### Video Guardrail (SeedVR2 7B)
On 4-second video clips, SeedVR2 7B cuts temporal shimmer by `~37%` over 3B — **but peaks at `28.4 GB` VRAM** and can trigger `CUDA error: illegal memory access` inside `comfy_kitchen int8_linear` on heavy runs. Always insert `SeedVR2TemporalChunk` (`chunking_mode="auto"`) + `SeedVR2TemporalMerge` on 32 GB GPUs, or route long video to SeedVR2 3B.
