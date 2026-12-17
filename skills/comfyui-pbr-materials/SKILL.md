---
name: comfyui-pbr-material-generator
description: >
  Generate six 3D PBR texture maps (Albedo, Depth, Normal, Roughness, Metalness, AO)
  from any flat diffusely lit photo with zero AI model downloads using
  aimpowerment/ComfyUI-PBR-Material-Generator (Apache-2.0) in ComfyUI or pure PyTorch
  on AMD ROCm 10.0, NVIDIA CUDA, or CPU, and wire them cleanly into Blender 4.5 Cycles.
---

# ComfyUI PBR Material Generator Skill (Robotika Lab Tested #030)

Use this skill when generating **fast, zero-weight, 100% Apache-2.0 2D PBR tile maps** for homogeneous architectural surfaces (concrete, walnut timber, honed basalt, stone, plaster, masonry, continuous brushed metal) on clean world-space UVs in Blender 4.5 Cycles AgX, Unreal, or Godot.

## When to Use vs. Skip

- **USE** on **flat, diffusely lit, homogeneous continuous surfaces** (board-formed concrete, timber, basalt, stone, raw brick, stucco, fabric, continuous brushed metal) mapped onto **clean planar/world-space UVs**.
- **SKIP** on **painted decals, warning stripes, text, or harshly shadowed photos** (dark paint carves fake 3D canyons in Depth/Normal) and **NEVER trust auto-metalness on dark metals or bright matte surfaces** (real dark oxidized bronze scored exact `0.000` plastic at `strength=0.75`, while dusty matte white chalk scored `0.37–0.90` gleaming chrome!).
- **AVOID THE HYDRO-DIP TRAP:** Never triplanar-wrap drawn panel-and-rivet sheets onto single-mesh `Direct3D-V3` vehicles or curved robot arms — it stamps riveted armor straight onto rubber tires and slices fake bolts in half across curves. Use a dedicated semantic 3D UV mesh painter for complex multi-material vehicles.

## Zero-Weight Installation

```bash
cd ~/ComfyUI/custom_nodes
git clone --depth 1 https://github.com/aimpowerment/ComfyUI-PBR-Material-Generator.git
# Zero pip installs needed (uses existing torch, numpy, Pillow) · Zero AI weights!
```

## Mandatory Production Guardrails (Caught Live on AMD Strix Halo ROCm 10.0)

1. **Move Tensor to GPU (`263.9×` Speedup at `1024px`):** Stock `pbr_material_node.py` runs on CPU (`900 ms` vs `3.41 ms` ROCm GPU at `1024px`; `613×` at `512px`). Call `image = image.to(device)` before processing and `.cpu()` on return.
2. **Fix Zero-Padding Tile Seam Moat (`-35.0%` to `-64.5%` Border Cliff):** Lines `326` and `337` use zero-padded `F.avg_pool2d(..., padding=s)`. Replace with `F.pad(..., (s, s, s, s), mode="circular")` + `padding=0` so tiled textures wrap cleanly without dark edge trenches.
3. **Avoid the `4K` Serial PNG Stall (`+13.23 s`):** At `4096×4096`, GPU math takes `102.5 ms` while `_save_tensor` writes 6 uncompressed preview PNGs in `13.23 s`. Bypass preview PNG writes (or set `compress_level=1`) for headless batch jobs.
4. **Fix Preview-Only Override Bug (`MAD = 44.65`):** Lines `375–399` use optional `height_depth / normal_map / ...` overrides ONLY for the Three.js preview widget and ignore them on the node's output pins (`result`). Patch line `399` to return `active_*` (or wire external AI depth like `FastForks MoGe-2` directly downstream).
5. **Default Metalness & De-Light Hygiene:** `metalness_strength` defaults to `0.0` (all black). Keep `delight_strength <= 0.25` on dark metals/carbon (its fixed `33×33` kernel washes dark charcoal toward `0.5` gray and shrinks to `0.8%` of frame at `4K`). Keep `invert_normal_y=False` for Blender (**OpenGL `+Y`**) or `True` for Unreal (**DirectX `-Y`**).

## Direct Headless PyTorch / ROCm Batch Snippet (With Circular Padding Fix)

```python
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
img = torch.from_numpy(np.asarray(Image.open("surface.jpg").convert("RGB"), dtype=np.float32) / 255.0).unsqueeze(0).to(device)
h = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

# Seamless circular-padded depth (fixes upstream -35%..-64.5% border moat!)
s = 1
d = F.avg_pool2d(F.pad(h.unsqueeze(1), (s, s, s, s), mode="circular"), 2 * s + 1, stride=1).squeeze(1)
d = torch.clamp((d - 0.5) * 1.3 + 0.5, 0.0, 1.0)

# OpenGL +Y Normal map (Blender native) with circular wrap
hp = F.pad(d.unsqueeze(1), (1, 1, 1, 1), mode="circular").squeeze(1)
dx = (hp[:, 1:-1, 2:] - hp[:, 1:-1, :-2]) * 0.5 * 3.0
dy = (hp[:, 2:, 1:-1] - hp[:, :-2, 1:-1]) * 0.5 * 3.0
nx, ny, nz = -dx, -dy, torch.ones_like(dx)
nrm = torch.sqrt(nx**2 + ny**2 + nz**2 + 1e-8)
normal_rgb = torch.stack([nx / nrm * 0.5 + 0.5, ny / nrm * 0.5 + 0.5, nz / nrm * 0.5 + 0.5], dim=-1)
```

## Verified Telemetry Reference (AMD Strix Halo `ROCm 10.0`)

- **Math Speed (`1024px`):** `3.41 ms` ROCm GPU (`6.00 ms` w/ delight) vs `900.0 ms` stock CPU (**`263.9×`**)
- **Math Speed (`4096px`):** `102.5 ms` ROCm GPU vs `1,180.6 ms` CPU (`11.5×`) + `13.23 s` serial PNG I/O
- **Memory & Purity:** `0 B` AI weights, `0 B` swap, **`0.000 GB` post-exit GTT leak** (`63.168 → 63.168 GB`)
- **Licenses:** Repo = **Apache-2.0**; bundled `Three.js r170` & `fflate 0.8.2` = **MIT** (**100% Commercial Green**).

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-07-comfyui-pbr-materials · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-07-comfyui-pbr-materials/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
