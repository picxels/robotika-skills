---
name: diffusers-js-linux-webgpu
description: Run Hugging Face Diffusers.js (@huggingface/diffusers@0.0.1-preview.2) client-side image and video diffusion inside Linux Chromium RADV Vulkan WebGPU on AMD Strix Halo, including exact Vulkan launch flags, diffusers.min.js static serving, Bonsai 1-bit 768px ceilings, and silent failure traps.
---

# Diffusers.js (`@huggingface/diffusers@0.0.1-preview.2`) — Browser WebGPU Skill

Use this skill whenever an agent or developer wants **client-side browser WebGPU image or short MP4 video generation** using **`@huggingface/diffusers@0.0.1-preview.2`** (`Apache-2.0`) on **Linux Chromium (`150.0.7871.181+`) + AMD RDNA-3 (`Radeon 8060S` / Mesa RADV)** or other WebGPU browsers.

## 1. Decision Gate & Per-Model Licensing

- **Commercial-Safe Browser Stills (`Apache-2.0`):** `prism-ml/bonsai-image-binary-4B-mlx-1bit` (`~2.1 GB`, `512×512` in `9.67–9.78 s`, `768×768` in `18.93 s`, `+3.32–4.51 GiB` ΔGTT). **NEVER exceed `768×768` on Linux RADV** (`1024×1024` silently outputs solid black and poisons the Dawn Vulkan device).
- **Non-Commercial Speed Champion (`CC BY-NC 4.0`):** `carlofkl/DreamLite-mobile` (`3.6 GB`, `1024×1024` in `9.11 s` cold / `6.30 s` 2nd / **`3.75 s` warm**, `+5.26 GiB` ΔGTT). **NEVER run at `512×512`** (over-zoomed framing crops portrait heads above the lips).
- **Short Browser Video (`Apache-2.0` base / `CC BY-NC` CausVid LoRA):** `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` + `Kijai/WanVideo_comfy` (`6.7 GB`, `448×256`, `9f` in `27.77 s` or `17f` in `48.09 s`, `+12.71 GiB` ΔGTT, H.264 MP4 via WebCodecs `export_to_video`).
- **Do NOT Use on Linux RADV Vulkan WebGPU:**
  - `prism-ml/bonsai-image-ternary-4B-mlx-2bit` (`3.9 GB`, `Apache-2.0`): `512` = 100% magenta/green static (`31.56 s`), `768` = 100% solid black (`83.29 s`), `1024` = `VK_ERROR_DEVICE_LOST`.
  - `kandinskylab/Kandinsky-ImageSR-2.0-GGUF` (`4.4 GB`, `MIT`): crashes at `DL vae: 13%` under `enable_model_cpu_offload()`, and silently outputs 100% solid black without offload (`24.5–24.7 s`).

## 2. Five Mandatory Bench-Verified Guardrails (Linux AMD RDNA-3 Vulkan)

1. **Mandatory Linux Chromium Vulkan Flags:** Stock headless Linux Chromium returns `navigator.gpu.requestAdapter() === null`. Passing `--enable-unsafe-webgpu --ignore-gpu-blocklist` alone silently falls back to CPU SwiftShader (`1 GiB` `maxBufferSize`, no `shader-f16`). Launch with:
   `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist`
   to unlock the AMD RDNA-3 hardware adapter (`4.29 GB` `maxBufferSize`, `shader-f16`, `subgroups`).
2. **Import `diffusers.min.js` on Zero-Bundler Pages:** Serving `node_modules/@huggingface/diffusers/index.js` directly in `<script type="module">` fails with `Failed to resolve module specifier "@huggingface/tokenizers"`. Copy or serve `diffusers.min.js` (which inlines `@huggingface/jinja`, `@huggingface/kernels`, and `@huggingface/tokenizers`) over `http://127.0.0.1` or `https://` (`navigator.gpu` requires a secure context).
3. **Never Trust `checkAvailability()` or `exit code 0` Without Pixel Checks:** All 8 `SUPPORTED_MODELS` families returned `{ ok: true }` on RDNA-3 Vulkan, yet `Bonsai 2-bit`, `Bonsai 1-bit` at `1024×1024`, and `Kandinsky-ImageSR` exited `0` while writing 100% static noise or solid pitch-black PNGs.
4. **Omit `device_map: "cpu"` + `enable_model_cpu_offload()` on Linux RADV:** Following `AGENTS.md`'s offload snippet caused `vkQueueSubmit failed with VK_ERROR_DEVICE_LOST` during VAE upload/readback (`DL vae: 13%` on Kandinsky; `mapAsync` on Wan `17f`). Default direct WebGPU placement ran cleanly when weights fit in GTT/VRAM.
5. **Respect `Bonsai 1-bit` `768×768` Ceiling & IndexedDB Disk Bloat:** Running `Bonsai 1-bit` at `1024×1024` (`47.93 s`) produces solid black and immediately poisons the Vulkan context (`VK_ERROR_DEVICE_LOST` in `0.05 s` on the next call). Also note Chromium's IndexedDB cache expanded to `45 GB` across the 5 tested models (`18.6 GB` raw weights).

## 3. Verified Minimal Static Setup

```bash
npm install --save-exact @huggingface/diffusers@0.0.1-preview.2
cp node_modules/@huggingface/diffusers/diffusers.min.js ./diffusers.min.js
python3 -m http.server 4173 --bind 127.0.0.1
# Launch Linux Chromium with hardware RADV Vulkan WebGPU:
chromium --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist http://127.0.0.1:4173/
```

```js
import { DiffusionPipeline, Generator } from "./diffusers.min.js";

// Apache-2.0 commercial-safe path (strictly cap <= 768x768 on Linux RADV):
const pipe = await DiffusionPipeline.from_pretrained("prism-ml/bonsai-image-binary-4B-mlx-1bit");
const { images } = await pipe({
  prompt: "Editorial 35mm portrait of a retro-futurist android with exposed chrome neck",
  width: 768,
  height: 768,
  num_inference_steps: 4,
  generator: new Generator().manual_seed(42),
});
const blob = await images[0].toBlob("image/png");
await pipe.dispose();
```

## 4. Measured Reference Telemetry (AMD Strix Halo Linux · Chromium `150.0.7871.181` RADV)

| Model | Config | Load | Infer | Peak ΔGTT | Real Pixel Audit |
| --- | --- | :---: | :---: | :---: | :--- |
| `carlofkl/DreamLite-mobile` | `512×512` · `4` steps | `80.99 s` | `9.11 s` | `+5.26 GiB` | FAIL (crops face above lips) |
| `carlofkl/DreamLite-mobile` | `1024×1024` · `4` steps (run 2 / 3) | `80.99 s` | **`6.30 s` / `3.75 s`** | `+5.26 GiB` | **PASS** (3 runs, 0 leak) |
| `bonsai-image-binary-4B-mlx-1bit` | `512×512` · `4` steps | `53.44 s` | **`9.67–9.78 s`** | `+3.32 GiB` | **PASS** (crisp `Apache-2.0`) |
| `bonsai-image-binary-4B-mlx-1bit` | `768×768` · `4` steps | `49.07 s` | **`18.93 s`** | `+4.51 GiB` | **BEST** (`Apache-2.0` ceiling) |
| `bonsai-image-binary-4B-mlx-1bit` | `1024×1024` · `4` steps | `63.85 s` | `47.93 s` | `+5.39 GiB` | FAIL (solid black + ctx lost) |
| `bonsai-image-ternary-4B-mlx-2bit` | `512` / `768` / `1024` | `~56 s` | `31.6 s` / `83.3 s` / FAIL | `+3.8–5.9 GiB` | FAIL (static / black / `DEVICE_LOST`) |
| `Kandinsky-ImageSR-2.0-GGUF` | Offload vs Direct (`256→512`) | `~75 s` | CRASH / `24.5 s` | `+9.16 GiB` | FAIL (`DEVICE_LOST` / solid black) |
| `Wan2.1-T2V-1.3B` + CausVid | Direct `448×256` · `9f` / `17f` | `135–154 s` | **`27.77 s` / `48.09 s`** | `+12.71 GiB` | MP4 OK (subtle motion, f10 flip) |

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-17-lab-diffusers-js-webgpu · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-17-lab-diffusers-js-webgpu/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
