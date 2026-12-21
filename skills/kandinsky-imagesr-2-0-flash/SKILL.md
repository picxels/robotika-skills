---
name: kandinsky-imagesr-2-0-flash
description: Lab-tested Kandinsky ImageSR 2.0 Flash (2B MIT 1-step prompt-free x1/x2/x4 upscaler) playbook covering BF16, GGUF Q8_0, INT8 ConvRot, and W4A8 ConvRot benchmarks on AMD Strix Halo ROCm 10.0 and CUDA, creativity dial guardrails for typography vs 1x deblurring, TAEF1 skin-stipple tradeoffs, and ROCm packaging fixes.
---

# Kandinsky ImageSR 2.0 Flash Playbook (Issue #054)

Verified on **AMD Strix Halo (`gfx1151`, 128 GB unified, ROCm 10.0 / HIP `7.15.26333`, PyTorch `2.13.0+rocm10.0.0`, `diffusers 0.43.0`, `comfy-kitchen 0.2.44`)** across `61` passed unit tests (`1` skipped) and 29 controlled `1x`, `2x`, and `4x` (`1024x1344`, `2048x2688`, `4096x4096`) renders co-resident beside a `63.15 GiB` local LLM server (`0 B` swap, `+0.0000 GB` post-exit GTT leak).

## 1. Verified Ungated Repositories & Licenses (All Commercial-Safe)

| Variant | Hugging Face Repo / File | Disk Size | License | Best Hardware Fit |
| --- | --- | ---: | --- | --- |
| **BF16 Base + FLUX VAE** | `kandinskylab/Kandinsky-ImageSR-2.0-Flash` | `4,072.9 MB` + `167.7 MB` VAE | `MIT` + `Apache-2.0` VAE | Default on `>= 16 GB` CUDA & unified ROCm (`3.71 s` `1024x1344`, `6.64 GiB` at `2048x2688`) |
| **GGUF `Q8_0`** | `kandinskylab/Kandinsky-ImageSR-2.0-Flash-GGUF` (`Kandinsky-ImageSR-2.0-Flash-Q8_0.gguf`) | `2,199.0 MB` | `MIT` | `8–12 GB` GPUs without `comfy-kitchen` (`5.00–6.17 GiB` peak, **`55.40 dB`** vs BF16) |
| **INT8 ConvRot** | `kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot` (`...-INT8-ConvRot.safetensors`) | `2,077.0 MB` | `MIT` | Fast-loading (`1.95 s`) 8-bit `comfy-kitchen` build (`4.87–6.04 GiB` peak, **`53.89 dB`** vs BF16) |
| **W4A8 ConvRot** | `kandinskylab/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot` (`...-W4A8-ConvRot.safetensors`) | **`1,202.6 MB`** | `MIT` | **`6–8 GB` GPUs** (**`4.06 GiB` peak** at `1024x1344`, **`5.23 GiB`** at `4096^2`, **`44.68 dB`** vs BF16; `10.82 s` load) |
| **TAEF1 Preview VAE** | `madebyollin/taef1` (`--taef1` / `pipe.use_taef1()`) | `19 MB` | `MIT` | **Draft previews only** (`2.34x` faster at `2048x2688`, but `27.09 dB` orange-peel skin grit at 100% zoom) |

> **Important:** Quantized runs still reference `--model kandinskylab/Kandinsky-ImageSR-2.0-Flash` (which supplies `model_index.json`, `transformer/config.json`, and the `167.7 MB` `FLUX.1-schnell` VAE) alongside `--transformer-weights <path-to-gguf-or-convrot.safetensors>`.

## 2. Measured AMD Strix Halo ROCm 10.0 Latency & Memory Table

- **`256x256 -> 1024x1024` (`x4`):**
  - `BF16 + FLUX VAE` (Triton `use_fused=True`): `14.933 s` cold JIT -> **`2.484 s` warm** (`10.961 GiB` peak alloc).
  - `BF16 + FLUX VAE` (PyTorch `use_fused=False`): `2.874 s` cold -> **`2.839 s` warm** (`7.462 GiB` peak alloc — **`-3.50 GiB` lower VRAM**!).
  - `BF16 + TAEF1`: **`1.594 s` warm** (`5.328 GiB` peak).
  - `INT8 ConvRot`: **`2.954 s` warm** (`5.567 GiB`) · `W4A8 ConvRot`: **`2.973 s` warm** (`4.758 GiB`) · `GGUF Q8_0`: **`3.217 s` warm** (`5.699 GiB`).
- **`512x672 -> 1024x1344` (`x2` Portrait):**
  - `BF16 + FLUX VAE`: **`3.707 s` warm** (`30.46 dB`, `0.8569` SSIM, `578.72` Laplacian sharpness = **`11.5x`** over Lanczos `50.26`).
  - `BF16 + TAEF1`: **`2.173 s` warm** (`5.034 GiB`, `29.54 dB`, `719.35` crunch).
  - `W4A8 ConvRot`: **`4.316 s` warm** (**`4.058 GiB` peak**, `30.37 dB`, `44.68 dB` vs BF16).
  - `INT8 ConvRot`: **`4.352 s` warm** (`4.866 GiB`, `30.47 dB`, `53.89 dB` vs BF16).
  - `GGUF Q8_0`: **`4.516 s` warm** (`4.999 GiB`, `30.46 dB`, `55.40 dB` vs BF16).
- **`512x672 -> 2048x2688` (`x4` Wall-Poster):**
  - `BF16 + FLUX VAE`: **`21.542 s` warm** in **`6.643 GiB` peak** (`4.26x` lower memory than `ComfyUI-Steppe`'s `28.31 GB` untiled `FLUX.2` VAE spike).
  - `BF16 + TAEF1`: **`9.195 s` warm (`2.34x` faster)** in **`5.038 GiB` peak**.
- **`1024x1024 -> 1024x1024` (`x1`) / `2048x2048` (`x2`) / `4096x4096` (`x4`, 16.8 MP):**
  - `BF16 + FLUX VAE`: `1024^2` = **`2.513 s`** (`7.462 GiB`) · `2048^2` = **`13.219 s`** (`9.084 GiB`) · `4096^2` = **`53.756 s`** (`7.932 GiB`).
  - `BF16 + TAEF1` at `4096^2`: **`28.795 s`** (`6.718 GiB`).
  - Quantized at `4096^2`: `W4A8 ConvRot` = `63.821 s` (**`5.228 GiB` peak**, `37.33 dB` vs BF16) · `INT8 ConvRot` = `63.822 s` (`6.037 GiB`, `37.95 dB`) · `GGUF Q8_0` = `65.725 s` (`6.170 GiB`, `37.96 dB`).

## 3. Mandatory Production Guardrails & Error Fixes

1. **ROCm / Custom-Torch Packaging Fix (`ImportError: huggingface-hub>=2.4.0,<3.0` + `cu13` Overwrite):**
   - `kandinsky-image-sr` (`v1.2.0`) pins `huggingface-hub>=1.32,<2` and `transformers>=5.20,<6` in `pyproject.toml`. Installing unpinned `transformers>=5.24` (`5.27.1`) raises `ImportError: huggingface-hub>=2.4.0,<3.0 is required for a normal functioning of this module, but found huggingface-hub==1.33.0`, and `pip install .` without `--no-deps` pulls CUDA `torch` wheels over ROCm.
   - **Fix:** Install pure dependencies into your existing ROCm/CUDA PyTorch venv using `--no-deps` with `"huggingface-hub>=2.4.0,<3.0"` and `"tokenizers>=0.23.1,<0.24.0"`.
2. **Keep `attention="native"` and `compile_dit=False` on Flash:**
   - Flash uses `31x31` neighborhood attention (`flash_layout` in `transformer/config.json`) and automatically enables `pipe.enable_acceleration()`. Passing `--compile-dit` or `--attention flash` raises `ValueError: Flash and --accelerate require native attention and --compile-dit off`. On NVIDIA CUDA, install a matching `natten==0.21.7` wheel for `~10x` faster `4096^2` neighborhood attention (`4.58 s` H100 vs `53.76 s` ROCm `neighborhood_sdpa` Python loop).
3. **Workload-Specific `creativity` (`0..8`) Routing (No Single Universal Default):**
   - **Portraits, materials, chrome & `1x` deblurring -> `creativity=4` (default):** On `1x` blurry/JPEG inputs, `creativity=0` (`one_step_t=0.005`) is a **dead no-op** (`Laplacian 23.72` vs degraded `24.58`), whereas `creativity=4` (`t=0.05`) lifts sharpness `4.9x` (`121.30`, `+1.04 dB` PSNR).
   - **`2x` screenshots, UI, signage & small text -> `creativity=0` (`t=0.07`):** Default `creativity=4` (`t=0.15`) mutated `09:40 BOARDING` into `0S:40 BOAROING` (`27.63 dB` vs `c=0`'s clean `31.22 dB`).
   - **Never trust `4x` on sub-6px text, and avoid `creativity=8`:** At `4x` from `256 px`, sub-6px lettering (`09:40 BOARDING`) mutated to `0S:40 BOAROING` even at `creativity=0` (larger `~14 px` engraved numerals like `015 030 045 060 075` survived `4x` cleanly). `creativity=8` etched harsh edge halos onto brass gauges (`PSNR 30.84 -> 22.80 dB`).
4. **Never Use `--taef1` (`pipe.use_taef1()`) for Final Archival Deliverables:**
   - `TAEF1` is great for `2.3x` faster interactive previews, but drops 100%-zoom `4096^2` portrait skin PSNR to `27.09 dB` vs `FLUX VAE` with visible quarter-Nyquist orange-peel stippling. Even `1.20 GB` `W4A8 ConvRot + FLUX VAE` (`31.24 dB` on the same skin crop) produces cleaner skin than `BF16 + TAEF1`.
5. **Disable Triton `_fused` on `<= 8 GB` GPUs (`pipe.transformer.use_fused = False`):**
   - On tight VRAM or one-shot CLI calls, `pipe.transformer.use_fused = False` avoids a `14.93 s` cold Triton JIT compile and saves up to `3.50 GiB` of peak allocator overhead while losing only `0.35 s` per `1024^2` image.

## 4. Minimal Verified Python Snippet

```python
from pathlib import Path
import torch
from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.quantization import load_quantized_pipeline
from kandinsky_image_sr.png import save_png

# Option A: Full BF16 + archival FLUX VAE (>= 12-16 GB GPU)
pipe = KandinskyImageSRPipeline.from_pretrained(
    "kandinskylab/Kandinsky-ImageSR-2.0-Flash", dtype=torch.bfloat16
).to("cuda")
pipe.enable_acceleration()

# Option B: 1.20 GB W4A8 ConvRot for 6-8 GB GPUs (4.06-5.23 GiB peak VRAM)
# pipe = load_quantized_pipeline(
#     "kandinskylab/Kandinsky-ImageSR-2.0-Flash",
#     Path("./quant/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot.safetensors"),
#     device="cuda", dtype=torch.bfloat16,
# )
# pipe.enable_acceleration()
# pipe.transformer.use_fused = False  # Saves ~3.5 GiB Triton JIT peak on 6-8 GB cards

with torch.inference_mode():
    # Use creativity=4 for photos/1x deblur, creativity=0 for 2x UI/small text
    img = pipe("input.png", upscale_factor=2, creativity=4).images[0]
save_png(img, Path("output.png"))
```

## 5. Cross-Tool Routing Matrix (#054 Flash 2B vs #015 4B / SeedVR2 vs #046 Steppe)

| Tool & Issue | Weights | 4x Poster Peak Memory | Best Workload | Avoid For |
| --- | ---: | ---: | --- | --- |
| **ImageSR 2.0 Flash 2B** (`#054`) | `1.20 GB` (`W4A8`) – `4.24 GB` (`BF16`) | **`5.23 GiB`** (`4096^2` W4A8) / **`6.64 GiB`** (`2048x2688` BF16) | `6–8 GB` GPUs, AMD ROCm (`ConvRot` works natively), `1x` deblur (`c=4`), `2x` portraits (`30.46 dB`) & dials (`075` intact) | `2x` small text at `c=4` (set `c=0`); `4x` sub-6px text; final prints with `--taef1` |
| **ImageSR 2.0 Original 4B** (`#015`) | `4.24 GB` (`Q8_0`) – `~8 GB` | `8.79–9.39 GiB` | `>=12 GB` CUDA cards & `2x` small text at default `c=4` (`28.36 dB`) via persistent warm worker | `6–8 GB` GPUs; cold one-shot CLI calls (`23.6s` load); `c=8` (`075 -> 076`) |
| **SeedVR2 7B / 3B** (`#015`) | `7.76 GB` / `3.22 GB` | `10.26–13.2 GiB` (`28.4 GB` vid) | Fastest `4x` human skin on NVIDIA (`2.92 s`, `29.59 dB` w/ `color_correction_method="lab"`) & short video | Any small text/UI (`BOAROING`/`BCARDING`); AMD ROCm `int8_convrot` |
| **ComfyUI-Steppe** (`#046`) | `39–445 MB` | `1.09 GB` + **`28.31 GB`** untiled FLUX.2 VAE | Mid-pipeline ComfyUI latent `2x` stills (`3.41 s`) & `16 -> 32 fps` Wan 2.1 video | Standalone JPEG/PNG files; `1x` deblurring; untiled `4x` on `<=24 GB` GPUs |

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-21-lab-kandinsky-imagesr-2-0-flash · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-21-lab-kandinsky-imagesr-2-0-flash/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
