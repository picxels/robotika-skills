---
name: robotika-ideogram-4-6-dev
description: "Lab-verified setup, strict JSON prompting guide, ComfyUI v0.48.0 API graphs, Snapback rules, and magazine-cover layout maps for Ideogram 4.6 Dev (int8). Tested on NVIDIA RTX 5090 (32 GB): 18.7 GiB peak VRAM, 6.0-8.0s/frame warm."
source: https://robotikamagazine.com/issues/2026-12-11-ideogram-4-6-dev
category: IMAGE & VIDEO
tested_on: NVIDIA RTX 5090 (32 GB) · ComfyUI v0.48.0
date: 2026-12-13
---

# Ideogram 4.6 Dev (int8 · ComfyUI v0.48.0) — Lab-Verified Prompting & Pipeline Skill

> Paste this entire `SKILL.md` into Claude, ChatGPT, Antigravity, Codex, or Cursor to install Ideogram 4.6 Dev cleanly, author spec-compliant strict JSON prompts, run headless ComfyUI `v0.48.0` graphs without hitting API traps, and build zero-drift multi-shot editorials or layout-mapped covers.

## 1. Lab-Verified Specs & Benchmarks

- **Model:** `Ideogram 4.6 Dev` (`9.3B` flow-matching DiT + `Qwen3-VL-8B` encoder + `flux2-vae`)
- **Bench Hardware:** NVIDIA RTX 5090 (32 GB, 400 W cap) — also fits **24 GB RTX 4090** cleanly
- **Peak Loaded VRAM (all 3 `int8` files resident, no MagicPrompt LoRA):** **`18,736 MiB` (`18.3 GiB`)**
- **Measured Warm Wall Time (12 steps, `euler`, `BasicGuider`):**
  - `1344×768` (16:9 widescreen): **`6.03–6.04 s`**
  - `1024×1344` (3:4 editorial portrait): **`8.01–8.02 s`**
- **Verified `Ideogram46Snapback` Precision (F01 -> F02 garment swap):**
  - Snapback **ON**: **`100.0%` exact `ΔRGB = 0` (`MAE = 0.000`)** on untouched face/background pixels
  - Snapback **OFF**: `0.0%` exact (`MAE = 3.041`)
- **License (`LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL`):** Code Apache-2.0; weights free for personal/non-commercial use **and** commercial use by businesses under **US$1M annual revenue** (commercial API/hosted inference excluded).
- **Resolution & Aspect Limits:** Multiples of `16` (`32` for edit inputs), up to 4K (`4096×4096`), aspect ratios up to `6:1` / `1:6`, multi-reference budget up to `20,480` combined image tokens.

---

## 2. Exact 3-File `int8` Setup (`17.95 GiB` Total · ComfyUI `v0.48.0+`)

Requires accepting the gated license once at `https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy` and exporting `HF_TOKEN`.

| Destination under `ComfyUI/models/` | Exact Filename | Size | HF Repo |
| --- | --- | ---: | --- |
| `diffusion_models/` | `ideogram_4.6_int8_convrot.safetensors` | `8.93 GiB` | `ideogram-ai/Ideogram-4.6-dev-Comfy` |
| `text_encoders/` | `qwen3vl_8b_int8_convrot.safetensors` | `8.71 GiB` | `Comfy-Org/Qwen3-VL` |
| `vae/` | `flux2-vae.safetensors` | `0.31 GiB` | `Comfy-Org/flux2-dev` |

```bash
git clone --branch v0.48.0 --depth 1 https://github.com/Comfy-Org/ComfyUI.git comfy-ideogram46
cd comfy-ideogram46
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt huggingface_hub

export HF_TOKEN="hf_your_token_here"
python - << 'PY'
import os, shutil
from huggingface_hub import hf_hub_download

tok = os.environ["HF_TOKEN"]
manifest = [
    ("ideogram-ai/Ideogram-4.6-dev-Comfy", "split_files/diffusion_models/ideogram_4.6_int8_convrot.safetensors", "models/diffusion_models"),
    ("Comfy-Org/Qwen3-VL", "split_files/text_encoders/qwen3vl_8b_int8_convrot.safetensors", "models/text_encoders"),
    ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors", "models/vae"),
]
for repo, remote_path, dst_dir in manifest:
    os.makedirs(dst_dir, exist_ok=True)
    cached = hf_hub_download(repo_id=repo, filename=remote_path, token=tok)
    target = os.path.join(dst_dir, os.path.basename(remote_path))
    if not os.path.exists(target):
        shutil.copy2(cached, target)
    print("READY:", target)
PY

python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
```

---

## 3. Five Fatal Traps to Avoid (Lab-Verified)

1. **NEVER run local `Ideogram46MagicPrompt` in ComfyUI:** Loading the 8B Qwen3-VL LoRA (368 adapter patches) alongside the 18.7 GiB `int8` inference stack causes host RAM swap thrashing on 32 GB machines (measured collapse to `24.5 s/token`). Generate the strict JSON directly in your agent or Python script and pipe straight into `CLIPTextEncode`.
2. **Exact ComfyUI `v0.48.0` node names are `"ideogram4"` / `Ideogram4Scheduler` (NOT `46`):**
   - `CLIPLoader`: `{"type": "ideogram4"}`
   - `Ideogram4Scheduler`: `{"steps": 12, "width": W, "height": H, "mu": 1.25, "std": 2.25, "alpha": 0.25}`
   - `KSamplerSelect`: `{"sampler_name": "euler"}`
   - `BasicGuider` only (NO CFG negative pass)
3. **`ReferenceMultiLatent` requires ComfyUI V3 Autogrow keys + wired `vae`:**
   - Use `"positive": ["9", 0]` (NOT `"conditioning"`)
   - Use `"resolution": "keep resolution"`
   - **MUST connect `"vae": ["3", 0]`** — omitting `vae` silently ignores all reference images!
   - **MUST pass `"images.image1": ["55", 0]`** (and `"images.image2": ["56", 0]`, etc.) — passing `"images"` crashes with `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`.
4. **Custom aspect ratios anchored to a reference:** Wire an `EmptyFlux2LatentImage(W, H, 1)` into `SamplerCustomAdvanced.latent_image` instead of `ReferenceMultiLatent` output `[2]`, and set matching `W, H` on `Ideogram4Scheduler`.
5. **Snapback ON vs OFF & Brand Logos:**
   - Turn `Ideogram46Snapback` (`change_threshold=15, blur=8, feather=60, shade_match=True`, `reference` = `image 1` ONLY) **ON** for localized garment/material swaps, color edits, object edits, and cover typography on a static photo.
   - Turn `Ideogram46Snapback` **OFF** for new scenes, camera angles, full-body restages, aspect-ratio jumps, or global relights.
   - Never ask generative AI to replicate bespoke custom brand logo vector geometry — render clean text-free art + a transparent foreground subject mask (`*-fg.png`) and composite the exact brand mark live in code/layout.

---

## 4. Official Strict JSON Prompting Guide

Always serialize prompts as compact UTF-8 JSON with **no extra whitespace**:
```python
prompt_str = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
```

### A. Text-to-Image (T2I) Strict Schema

Rules:
- Preserve exact key order inside `style_description`:
  - **Photography:** `aesthetics` -> `lighting` -> `photo` -> `medium` -> `color_palette`
  - **Illustration / Design:** `aesthetics` -> `lighting` -> `medium` -> `art_style` -> `color_palette`
- Hex colors MUST be uppercase `#RRGGBB`.
- Inside `compositional_deconstruction`, `background` comes before `elements`.
- `bbox` coordinates are `[y_min, x_min, y_max, x_max]` normalized to integers `0–1000`.
- Element types:
  - `"obj"`: keys strictly `type`, `bbox`, `desc`, `color_palette`
  - `"text"`: keys strictly `type`, `bbox`, `text`, `desc`, `color_palette`

```json
{
  "high_level_description": "A high-fashion editorial three-quarter portrait of a poised woman standing on a rain-slicked cyberpunk boulevard at night, wearing a sculpted crystal-clear transparent PVC trench coat glistening with raindrops over a sleek minimalist matte-black silk column dress.",
  "style_description": {
    "aesthetics": "Luxury editorial fashion photography inspired by Blade Runner noir; refined, crisp, atmospheric, zero clutter.",
    "lighting": "Cool cyan mist overhead with vermilion and warm amber neon rim lights grazing the wet transparent vinyl coat and cheekbones.",
    "photo": "Shot on 35mm medium-format editorial glass at f/2.0, natural skin texture, crisp raindrop bokeh, subtle film grain.",
    "medium": "High-resolution editorial fashion photograph.",
    "color_palette": ["#0B1826", "#1D4E63", "#D62328", "#F2A649", "#121317"]
  },
  "compositional_deconstruction": {
    "background": "Rain-streaked cyberpunk megacity boulevard receding into cyan atmospheric fog with vertical crimson and turquoise bokeh neon signs and mirror-wet dark asphalt.",
    "elements": [
      {
        "type": "obj",
        "bbox": [68, 165, 995, 845],
        "desc": "Poised fashion model with slicked-back wet black bob hair, sharp cheekbones, deep crimson matte lips, wearing a tailored crystal-clear transparent PVC trench coat beaded with water droplets and a clear buckle belt over a fitted sleeveless matte-black silk column dress, left hand resting casually in her coat pocket.",
        "color_palette": ["#121317", "#E6EEF5", "#8B1D2C", "#D62328"]
      }
    ]
  }
}
```

### B. Image Edit & Multi-Image Reference Strict Schema (`instruction_caption`)

Rules:
- Single top-level key: `"instruction_caption"`.
- Exactly **5 required ordered fields**:
  1. `high_level_instruction` (string)
  2. `content_change_instructions` (array of `{"type": "...", "desc": "..."}`)
  3. `content_that_stay_the_same` (array of `{"type": "...", "desc": "..."}`)
  4. `style_change_instructions` (array of `{"type": "...", "desc": "..."}`)
  5. `style_that_stay_the_same` (array of `{"type": "...", "desc": "..."}`)
- Refer to reference slots explicitly as `"image 1"`, `"image 2"`, etc.

```json
{
  "instruction_caption": {
    "high_level_instruction": "Swap the crystal-clear transparent PVC trench coat in image 1 to a dark charcoal smoked-tint translucent vinyl trench coat with fine vermilion-red seam piping and a taller structured collar, keeping the woman, her face, wet hair, black dress, and rainy neon street completely unchanged.",
    "content_change_instructions": [
      {
        "type": "obj",
        "desc": "Transform the crystal-clear PVC trench coat in image 1 into a dark charcoal smoked translucent vinyl trench coat with fine vermilion-red (#D62328) stitched seam piping along the lapels, cuffs, and belt loops, retaining realistic raindrop beads and wet specular highlights."
      }
    ],
    "content_that_stay_the_same": [
      {
        "type": "obj",
        "desc": "Keep the exact woman from image 1 — identical face, eyes, crimson matte lips, slicked-back wet black bob hair, posture, hands, matte-black dress underneath, and the entire rainy neon cyberpunk boulevard background."
      }
    ],
    "style_change_instructions": [
      {
        "type": "lighting",
        "desc": "Slightly deepen the specular contrast across the new charcoal-smoked vinyl surface so the thin vermilion piping catches the neon edge light."
      }
    ],
    "style_that_stay_the_same": [
      {
        "type": "photo",
        "desc": "Preserve the exact 35mm editorial photography grain, lens depth of field, cyan-vermilion-amber color grading, and framing of image 1."
      }
    ]
  }
}
```

### C. Reusable 3-Zone Magazine Cover Spatial Map (`0–1000` JSON Coords)

Use this layout map to generate clean, **zero-text / zero-logo** mobile & print covers (`768×1344` 9:16 or `1024×1344` 3:4) designed for live brand mastheads and transparent crown masks:
- **Top `[0, 0, 180, 1000]` (Masthead Zone):** Open uncluttered atmospheric backdrop for the real site logo (subject's crown may overlap into `[105, 360, 180, 640]` when paired with a foreground mask cutout).
- **Middle `[140, 180, 740, 820]` (Hero Subject Safe Zone):** Subject or hardware framed strictly within `x=[180..820]` so narrow phone viewports never clip faces or edges.
- **Bottom `[720, 40, 980, 960]` (Cover-Line Quiet Zone):** Deep moody shadow / dark garment / wet dark asphalt (`#06080C`–`#141820`) so live resizable white + vermilion cover typography stays legible at every reader zoom level.

---

## 5. Verified ComfyUI `v0.48.0` Headless Edit Graph (Python)

```python
import json, urllib.request

def build_ideogram46_edit_graph(
    image1_filename: str,
    instruction_obj: dict,
    width: int = 1024,
    height: int = 1344,
    seed: int = 204902,
    prefix: str = "ideogram46_edit",
    use_snapback: bool = True,
    custom_aspect: bool = False,
    image2_filename: str | None = None,
) -> dict:
    ref_inputs = {
        "positive": ["9", 0],
        "resolution": "keep resolution",
        "vae": ["3", 0],                  # REQUIRED — omitting silently ignores refs
        "images.image1": ["55", 0],       # ComfyUI v0.48 V3 Autogrow key!
    }
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ideogram_4.6_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "ideogram4", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "55": {"class_type": "LoadImage", "inputs": {"image": image1_filename}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": json.dumps(instruction_obj, separators=(",", ":"), ensure_ascii=False)}},
        "59": {"class_type": "ReferenceMultiLatent", "inputs": ref_inputs},
        "10": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "12": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["59", 0]}},
        "15": {"class_type": "Ideogram4Scheduler", "inputs": {"steps": 12, "width": width, "height": height, "mu": 1.25, "std": 2.25, "alpha": 0.25}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
    }
    if image2_filename:
        graph["56"] = {"class_type": "LoadImage", "inputs": {"image": image2_filename}}
        ref_inputs["images.image2"] = ["56", 0]

    if custom_aspect:
        graph["17"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
        latent_ref = ["17", 0]
    else:
        latent_ref = ["59", 2]

    graph["13"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {"noise": ["11", 0], "guider": ["12", 0], "sampler": ["10", 0], "sigmas": ["15", 0], "latent_image": latent_ref},
    }

    if use_snapback:
        graph["61"] = {
            "class_type": "Ideogram46Snapback",
            "inputs": {"image": ["14", 0], "reference": ["55", 0], "change_threshold": 15, "blur": 8, "feather": 60, "shade_match": True},
        }
        graph["18"] = {"class_type": "SaveImage", "inputs": {"images": ["61", 0], "filename_prefix": prefix}}
    else:
        graph["18"] = {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": prefix}}

    return graph
```

## 6. Official References

- Model Weights (ComfyUI `int8`): https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy
- Base Model Card: https://huggingface.co/ideogram-ai/Ideogram-4.6-dev
- Official Prompting Spec: https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md
- ComfyUI `v0.48.0` Release: https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0
