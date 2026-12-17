---
name: comfyui-seamless-tiling
description: Generate mathematically zero-seam 2-axis textures and 1-axis cylindrical architectural wall elevations natively in ComfyUI v0.49.0 (SeamlessTiling + SeamlessTilingVAE + ImageOffset) chained with Issue #030 GPU circular/directional PBR extraction on AMD Strix Halo ROCm 10.0 or NVIDIA GPUs.
---

# ComfyUI v0.49.0 Core Seamless Tiling + Directional GPU PBR Pipeline

Use this skill whenever an agent or technical artist needs **infinite zero-seam 2D surface textures** (concrete, brick, stone, wood, aerospace panels) or **1-axis horizontal architectural wall elevations** (dado rails, fluted paneling with floor baseboard & ceiling cornice) from modern RoPE Diffusion Transformers (`FLUX.1`, `FLUX.3`, `Z-Image`, `Qwen Image`, `Qwen Image Edit`, `Krea 2`, `Ideogram 4.6`, `MOSS-Image`) piped straight into **Blender / Unreal / MuJoCo PBR shaders**.

## 1. Decision Gate — When to Use & When NOT to Use

- **USE 2-Axis (`tile_x=True, tile_y=True`):** Isotropic architectural & industrial materials (board-formed concrete, running-bond brick, stone, asphalt, brushed titanium panels, fabric, ground terrain).
- **USE 1-Axis Cylinder (`tile_x=True, tile_y=False`):** Floor-to-ceiling gallery walls, trim sheets, architectural friezes, curved room backdrops, panoramic horizons. Runs **`1.31×`** standard time (`21.2 s` vs `35.6 s` 2-axis) and uses **`3.4×` less extra VAE VRAM (`+1.52 GB` vs `+5.17 GB`)**.
- **DO NOT USE ON:** Perspective interiors, vanishing-point hallways, portraits, hero vehicles, or centered focal subjects (Torus Attention shoves geometry sideways into Escher pillars and causes `4.54×` vertical wrap crashes).
- **COMMERCIAL LICENSE GATE:**
  - ComfyUI core (`nodes_seamless.py`, `torus.py`, `sd.py`) is **`GPL-3.0`**; generated outputs inherit the diffusion checkpoint license.
  - For **100% Apache-2.0 commercial-green** deliverables, load **`Z-Image`**, **`Qwen Image`**, or **`FLUX.1 schnell`**.
  - **`FLUX.3 Klein` (`5.6B`)** uses the **FLUX Kommunity License** (free commercial use under `$5M` annual revenue; commercial license required above `$5M`).
  - Issue #030 GPU circular PBR extractor is **`100% Apache-2.0`** (`0 B` AI weights).

## 2. Five Mandatory Guardrails (Bench-Verified on AMD Strix Halo ROCm 10.0)

1. **NEVER omit `SeamlessTilingVAE`:** Running `SeamlessTiling` alone with a stock zero-padded VAE leaves a **`1.37×–1.48×` bleached crosshair border halo**. Always wire BOTH `SeamlessTiling` and `SeamlessTilingVAE` with identical `(tile_x, tile_y)` booleans.
2. **Budget for the `SEAMLESS_PAD = 18` VAE Decode Spike:** `comfy/sd.py` wraps `18` latent cells per tiled edge (`64×64 → 100×100 = 2.44×` decode pixel area at `1024px`), adding **`+5.17 GB` peak GTT/VRAM** (`+10.40 → +15.57 GB`) for 2-axis and **`+1.52 GB`** for 1-axis. On `16 GB` GPUs at `2048px+`, replace `VAEDecode` with `VAEDecodeTiled` (which natively preserves `seamless_pad` / `seamless_crop`).
3. **Expect Silent Sparse-Attention Disable (`2.00×–2.15×` Wall Time):** `comfy_extras/nodes_sparse_attention.py:97` silently disables `BlockSparseAttention` whenever `seamless_tiling` is active, and `torus.py:118` forces `low_precision_attention=False`. Budget `~2.15×` standard time for 2-axis (`32.5–35.6 s` vs `15.5 s` on Halo) and `~1.31×` for 1-axis (`21.2 s`).
4. **Match Directional Padding in Downstream PBR:** Pair 2-axis tiles with `circular` X + `circular` Y padding in Issue #030's GPU PBR extractor (`8.8 ms` on Halo), and pair 1-axis wall elevations with **`circular` X + `replicate` Y** padding so floor baseboard AO never bleeds into ceiling cornices.
5. **Verify Programmatically via `ImageOffset` + Seam Ratio Gate:** Wire ComfyUI's native `ImageOffset` node (`unit: "percent"`, `unit.offset_x: 50.0`, `unit.offset_y: 50.0` — or `0.0` on non-tiled Y!) using flattened dotted keys in `/prompt` JSON, and assert `seam_ratio <= 1.15` before exporting. For walls wider than `3×3`, blend `2–3` seamless seeds via world-space noise masks to eliminate low-frequency macro-rhythm.

## 3. Minimal Working Execution Flow

```bash
# 1. Confirm ComfyUI >= v0.49.0 core files exist (zero custom nodes required)
ls ~/ComfyUI/comfy_extras/nodes_seamless.py ~/ComfyUI/comfy/ldm/modules/torus.py

# 2. Wire graph:
#    UNETLoader -> SeamlessTiling(tile_x, tile_y) -> KSampler
#    VAELoader  -> SeamlessTilingVAE(tile_x, tile_y) -> VAEDecode (or VAEDecodeTiled)
#    VAEDecode  -> ImageOffset(unit="percent", unit.offset_x=50.0, unit.offset_y=50.0)
#    VAEDecode  -> Issue #030 Directional GPU PBR (albedo, depth, normal, roughness, metalness, ao)

# 3. Verify Halo memory hygiene after exit:
cat /sys/class/drm/card0/device/mem_info_gtt_used  # Expected: exact baseline (+0.0000 GB leak), 0 kB swap
```

## 4. Reference Bench Numbers (AMD Strix Halo ROCm 10.0, `FLUX.3 Klein int8`, `1024×1024`, `8 steps`)

- **Standard (`Off`):** `15.43–16.21 s`, `+10.40 GB` ΔGTT, `2.03×–6.09×` wrap seams (FAIL).
- **1-Axis Cylinder (`tile_x=True, tile_y=False`):** `21.16 s` (`1.31×`), `+11.97 GB` (`+1.52 GB` VAE), `0.40×` Normal X-seam, intact vertical hierarchy.
- **Model-Only (`Stock VAE`):** `30.91–31.54 s` (`2.00×`), `+10.40 GB`, `1.37×–1.48×` bleached border band (FAIL).
- **Full 2-Axis (`Torus + Seamless VAE`):** `32.45–35.57 s` (`2.15×`), `+15.62 GB` (`+5.17 GB` VAE, `3.02–3.53 s` decode), **`1.001×` Concrete / `1.079×` Brick / `0.65×–0.81×` Titanium**.
- **Chained Issue #030 GPU Circular PBR:** **`8.78–9.37 ms`** GPU math (`0.59–1.20 s` PNG I/O), AO seam collapsed `12.57× → 0.83×` (Titanium) and `6.94× → 0.65×` (Concrete).
- **Memory Hygiene:** `0 B` swap, exact **`+0.0000 GB`** post-exit ComfyUI GTT leak (`67,825,946,624 B → 67,825,946,624 B`).

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-16-lab-comfyui-seamless-tiling · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-16-lab-comfyui-seamless-tiling/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
