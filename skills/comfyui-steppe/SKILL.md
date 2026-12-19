---
name: comfyui-steppe-latent-upscaler
description: Lab-tested ComfyUI-Steppe (MIT) latent-space 2x/4x image and 2x spatial + 2x temporal (16->32 fps) video upscaler playbook with ROCm/CUDA torch.compile benchmarks, VAE decode bottlenecks, hff ringing guardrails, and mandatory torch.inference_mode() memory protection.
---

# ComfyUI-Steppe Latent Upscaler Skill (Issue #046)

Verified on **AMD Strix Halo (`gfx1151`, 128 GB unified, ROCm 10.0, PyTorch `2.13.0+rocm10.0.0`)** across 18 image benchmarks (`Steppe-FLUX.2` & `Steppe-Wan2.1`) and native `Wan2.1-T2V-1.3B` (`640x384`, 33f@16fps -> `1280x768`, 65f@32fps) video runs.

## Verified Models & Sizes (Ungated MIT)

| Model File | Repo | Size | Best Use |
| --- | --- | --- | --- |
| `steppe_flux_2_200M_1step.safetensors` | `TensorForger/Steppe-FLUX.2` | `385 MB` | Default 2x / chained 4x still images (FLUX.2 VAE) |
| `steppe_flux_2_20M_1step.safetensors` | `TensorForger/Steppe-FLUX.2` | `40 MB` | Ultra-fast 2x stills (`356–422 ms` Steppe pass) |
| `steppe_wan_2_1_200M_1step.safetensors` | `TensorForger/Steppe-Wan2.1` | `445 MB` | 2x spatial + 2x temporal (`16->32 fps`) Wan 2.1 video |
| `steppe_wan_2_1_20M_1step.safetensors` | `TensorForger/Steppe-Wan2.1` | `39 MB` | Low-VRAM (`0.63 GB`) 2x+2x Wan video (`4.37 s` Steppe pass) |

## Measured AMD Strix Halo ROCm 10.0 Benchmarks

- **512x512 -> 1024x1024 (`Steppe-FLUX.2`):**
  - `200M_1step` eager: `2,230 ms` cold / `1,694 ms` warm Steppe + `1,023 ms` FLUX.2 VAE decode = **`2.72 s` total** (`32.10 dB`, `0.9967` SSIM, `374.69` sharpness vs Lanczos `63.51`).
  - `200M_1step` (`compile=True`): `7,790 ms` cold warmup -> **`451.96 ms` warm (`3.75x` faster)** + `1,025 ms` VAE decode = **`1.48 s` total**.
  - `20M_1step` eager: **`356.13 ms` warm** Steppe + `2,753 ms` VAE decode (`31.93 dB`).
- **512x672 -> 1024x1344 Portrait (`Steppe-FLUX.2`):**
  - `200M_1step` (`hff=-1.0`): `2.10 s` Steppe + `1.31 s` VAE = **`3.41 s`** (`32.34 dB`, `0.9967` SSIM, `354.13` sharpness = **6.0x** over Lanczos `59.17`).
  - `200M_base` (30 steps): `69.13 s` (`g=1`) to `147.35 s` (`hff=0.85, g=4.0`) with worse PSNR (`31.23–32.02 dB`) than 1-step.
- **Chained 4x Portrait (`512x672 -> 2048x2688`, `torch.inference_mode()`):**
  - Pass 1 (`2.53 s`) + Pass 2 (`9.66 s`) = `12.19 s` Steppe (**`1.092 GB` peak**) + `9.41 s` FLUX.2 VAE decode (**`28.307 GB` peak**) = **`21.60 s` total**.
- **Native `Wan2.1-T2V-1.3B` Video (`640x384` 33f@16fps -> `1280x768` 65f@32fps):**
  - `200M_1step` eager: `28.16 s` Steppe (`1.398 GB` peak) + `108.75 s` Wan 3D VAE decode (`16.364 GB` peak) = **`136.90 s` total**.
  - `200M_1step` (`compile=True`): `19.61 s` cold -> **`9.60 s` warm (`2.93x` faster, `1.550 GB` peak)** + `110.97 s` VAE decode = **`120.57 s` total**.
  - `20M_1step` eager: **`4.37 s`** Steppe (`0.626 GB` peak) + `108.77 s` VAE decode = **`113.14 s` total**.

## Mandatory Production Guardrails

1. **ALWAYS wrap Python API calls in `with torch.inference_mode():`:** Running `up.upscale()` and `vae.decode()` outside `torch.inference_mode()` builds a massive autograd graph that crashed Wan 3D VAE decode at **`85.56 GB` allocated (`cuda.OutOfMemoryError`)**. Under `torch.inference_mode()`, Steppe peaks at `0.63–1.55 GB`.
2. **Budget for VAE decode, not Steppe's 45 ms headline:** Even at `452 ms` (`compile=True`), FLUX.2 VAE decode takes `1.02–2.75 s` (`69%` of wall time) on 1024 px stills and `28.31 GB` untiled at `2048x2688`. On Wan 2.1 `1280x768` 65-frame video, 3D VAE decode takes `108.7–111.0 s` (`89–96%` of total job time) and `16.36 GB`. Use `VAEDecodeTiled` on `<= 24 GB` GPUs.
3. **Lock `hff=-1.0, guidance=1.0` on typography and clean UI:** Setting `hff=0.85, guidance=2.0` on split-flap signage dropped PSNR by **`-3.65 dB`** (`32.58 -> 28.93 dB`), spiked Laplacian crunch `3.06x` (`304 -> 930`), and caused ringing halos around digits (`10:15`) plus wall noise.
4. **Never use `Steppe-Wan2.1` on still images or `200M_base` 30-step:** `Steppe-Wan2.1` smeared tiny background faces and softened text on stills (`30.70 dB` vs FLUX.2 `32.58 dB`). `200M_base` takes `70–149 s` with lower accuracy than `1-step`.
5. **Video temporal caveat:** `Steppe-Wan2.1` 32 fps cuts frame-to-frame flicker (`17.4 -> 10.8–11.6`) and peak velocity (`14.3 -> 9.4–10.0`), but `qa-video.py` shows interpolated odd frames (`f1, f3...`) soften (`p05_sh` `77.6% -> 40.0%`, `f1=33.1%`). Do not skip inspecting odd frames when auditing 32 fps outputs.
6. **MiniMax Media Wall:** Never use `Steppe-H3-Video` or `Steppe-H3-to-Flux.2` on public or commercial Robotika Magazine media.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-09-comfyui-steppe · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-09-comfyui-steppe/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
