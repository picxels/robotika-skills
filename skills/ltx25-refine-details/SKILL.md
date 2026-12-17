---
name: ltx25-refine-details-rocm-and-cuda
description: Run Lightricks LTX-2.5 22B IC-LoRA Refine Details (2x Full-HD 1920x1088 and Native 4K 3840x2176) in ComfyUI 0.49.0 natively on AMD Strix Halo (ROCm 10.0) or NVIDIA RTX 5090 / RTX PRO 6000 with zero tiled-VAE seams, official rendering-only prompts, and trailing-8-frame trim.
---

# LTX-2.5 22B IC-LoRA Refine Details — Verified Agent Playbook (Issue #024)

## Hardware & Memory Verification (Measured Live on AMD Strix Halo)
- **Tested Local Bench:** AMD Ryzen AI MAX+ 395 Strix Halo (`128 GB` unified, `Radeon 8060S gfx1151`), `ROCm 10.0.0`, `ComfyUI 0.49.0` (native `comfy-kitchen` HIP backend — zero CUDA shims).
- **2× Full-HD (`1920×1088`, Whole-Frame VAE):** `23.08–23.81 s/frame` (`41f` in `946.1 s`, `25f` in `585–595 s`), peak `+26.3–35.8 GB` ΔGTT, `0 B` swap, **`3.72×`** detail gain vs. `Lanczos 2×`.
- **Native 4K (`3840×2176`, Whole-Frame VAE):** `163.54 s/frame` (`9f` in `1471.9 s` across 49 spatial tiles), peak `+35.48 GB` ΔGTT, `0 B` swap, **`7.56×`** detail gain vs. `Lanczos 4×`.
- **Post-Teardown Memory Leak:** `0.00 GB` (`69.76 GB` pre-run → `69.61 GB` after stopping ComfyUI).
- **Cloud Burst Recommendation (Multi-Scene Native 4K):** `1× NVIDIA RTX PRO 6000 (96 GB)` keeps `use_tiled_encode=False` (zero seams) at Blackwell speed.

## Mandatory Quality & Reliability Laws

1. **NEVER run at `1×` native resolution on sub-720p footage:**
   - `1×` (`960×544`) measured only `35.4` sharpness (vs. `86.6` at `2×`) and subtly shifted upper eyelid geometry due to `32×` VAE spatial compression.
   - Always upscale the guide via `ImageScale` (`lanczos`) to at least **`2×`** (`1920×1088`, divisible by `32`) or **`4×`** (`3840×2176`).

2. **USE ONLY rendering-only prompts (Lightricks official model-card rule):**
   - `LTXVTiledFusionSampler` sends the global prompt to every `1024×576` tile. Naming objects causes hallucinations in sky/background tiles.
   - **Positive:** `sharp photographic detail, crisp natural texture, fine surface detail, clean edges, natural film grain, high resolution footage`
   - **Negative:** `blurry, soft, plastic, smeared detail, oversharpened halos, warped faces`

3. **ALWAYS pad `+8` frames (`8n+1`) and trim the trailing 8 frames:**
   - Verified across all 6 multi-block runs (`-11.2%` to `-36.8%` sharpness drop across `frames[-8:]`, including real live-action plates).
   - Example: render `41` frames and keep `33` frames (`25f` → keep `17f`):
     ```bash
     ffmpeg -y -i refined_41f.mp4 -frames:v 33 -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart refined_clean.mp4
     ```

4. **Zero-Seam VAE Encode Policy:**
   - **AMD Strix Halo (`128 GB`) / RTX PRO 6000 (`96 GB`):** Set `use_tiled_encode: false` on `LTXAddVideoICLoRAGuide`. Measured **71 seconds faster** (`946.1s` vs `1017.0s`), **`1.66 GB` leaner**, and eliminates `256 px` sky/ocean grid seams.
   - **16–32 GB GPUs (RTX 5060 Ti / RTX 5090):** Patch `ComfyUI/custom_nodes/ComfyUI-LTXVideo/iclora.py` to lift the hardcoded `max=512` / `max=256` tile caps, then use `use_tiled_encode: true, tile_size: 1536, tile_overlap: 512`:
     ```bash
     python3 -c "p='ComfyUI/custom_nodes/ComfyUI-LTXVideo/iclora.py'; s=open(p).read().replace('max=512','max=4096').replace('max=256','max=2048'); open(p,'w').write(s)"
     ```

## Model Downloads (Gated HF License — Accept First)

```bash
export HF_TOKEN="hf_your_token_here"
# 1. Refine Details IC-LoRA (1.25 GB)
hf download Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details \
  ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors \
  --local-dir ComfyUI/models/loras

# Required base models (ComfyUI standard directories):
#   models/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
#   models/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
#   models/vae/ltx-2.5-video-vae-conv-bf16.safetensors
```

## Exact ComfyUI API Workflow Graph (Python Template)

```python
SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"

def build_refine_graph(in_video_name, out_w=1920, out_h=1088, length=41, use_tiled_encode=False, seed=2026):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LTXICLoRALoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "type": "ltxv", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-video-vae-conv-bf16.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "sharp photographic detail, crisp natural texture, fine surface detail, clean edges, natural film grain, high resolution footage"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "blurry, soft, plastic, smeared detail, oversharpened halos, warped faces"}},
        "7": {"class_type": "LTXVConditioning", "inputs": {"positive": ["5", 0], "negative": ["6", 0], "frame_rate": 24.0}},
        "8": {"class_type": "LoadVideo", "inputs": {"file": in_video_name}},
        "9": {"class_type": "GetVideoComponents", "inputs": {"video": ["8", 0]}},
        "10": {"class_type": "ImageScale", "inputs": {"image": ["9", 0], "upscale_method": "lanczos", "width": out_w, "height": out_h, "crop": "disabled"}},
        "11": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": out_w, "height": out_h, "length": length, "batch_size": 1}},
        "12": {
            "class_type": "LTXAddVideoICLoRAGuide",
            "inputs": {
                "positive": ["7", 0], "negative": ["7", 1], "vae": ["4", 0], "latent": ["11", 0],
                "image": ["10", 0], "frame_idx": 0, "strength": 1.0,
                "latent_downscale_factor": ["2", 1], "crop": "disabled",
                "use_tiled_encode": use_tiled_encode, "tile_size": 1536 if use_tiled_encode else 256, "tile_overlap": 512 if use_tiled_encode else 64,
                "use_streaming": False, "tile_frames": length,
            },
        },
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "14": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS}},
        "15": {
            "class_type": "LTXVTiledFusionSampler",
            "inputs": {
                "model": ["2", 0], "positive": ["12", 0], "negative": ["12", 1], "latents": ["12", 2],
                "sigmas": ["14", 0], "sampler": ["13", 0], "vae": ["4", 0],
                "seed": seed, "cfg": 1.0,
                "tile_width": 1024, "tile_height": 576, "overlap_frac": 0.5,
                "blend_var": 0.05, "grid_cycle": 1, "tile_frames": length, "canvas_device": "auto",
            },
        },
        "16": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["15", 0], "vae": ["4", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}},
        "17": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "fps": 24.0}},
        "18": {"class_type": "SaveVideo", "inputs": {"video": ["17", 0], "filename_prefix": "ltx25_refined", "format": "auto", "codec": "auto"}},
    }
```

## ComfyUI API Output Gotcha (Important for Automation)
When reading `/history/{prompt_id}`, `LoadVideo` also emits entries inside `rec["outputs"]` with `"type": "input"`. Always filter strictly for `item.get("type", "output") == "output"` (or read node `"18"` specifically) so your script grabs the refined `SaveVideo` `.mp4` rather than the original input clip.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-15-lab-ltx25-refine-details · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-15-lab-ltx25-refine-details/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
