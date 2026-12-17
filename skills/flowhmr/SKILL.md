---
name: flowhmr-comfyui-amd-halo
description: Deploy and run ComfyUI-FlowHMR and upstream FlowHMR (52-joint SMPL-H 3D motion extraction, GRPO physics grounding, 4-camera turnarounds, and Blender .glb export) natively on AMD Strix Halo (ROCm 10.0) or NVIDIA GPUs without hitting supervision, PyTorch-overwrite, auto-device, or Pi4 camera-interval traps.
---

# ComfyUI-FlowHMR — Production Lab Playbook (AMD Strix Halo ROCm 10.0 & NVIDIA)

Verified live across **8 measured runs** on AMD Ryzen AI MAX+ 395 Strix Halo (`128 GB` unified memory, Radeon 8060S `gfx1151`, `ROCm 10.0.0`, `PyTorch 2.13.0+rocm10.0.0`, `ComfyUI 0.49.0`, `Blender 4.5`).

## 1. Prerequisites & License Gate (Check Before Installing!)

| Asset | Source | License / Access |
| :--- | :--- | :--- |
| `FlowHMR` (`flowhmr_latest` GRPO / `flowhmr_base`) | `huggingface.co/flowhmr/flowhmr` | Apache-2.0 (open) |
| `ComfyUI-FlowHMR` nodes | `github.com/Niutonian/ComfyUI-FlowHMR` | MIT (open) |
| `YOLOX-L` (`yolox_l.pth`, `415 MB`) | Megvii `YOLOX` `0.1.1rc0` | Apache-2.0 (open) |
| `SAM 3D Body` (`facebook/sam-3d-body-dinov3`) | Hugging Face gated repo | Meta SAM License (request access + `HF_TOKEN`) |
| `SMPL-H` (`neutral/model.npz`, `87.2 MB`) | `mano.is.tue.mpg.de` (Extended SMPL+H AMASS `smplh.tar.xz`) | **MPI Non-Commercial Research License** (commercial use requires Meshcapade license) |

> **NEVER bypass gating or redistribute `SMPL-H` / `SAM 3D Body` weights.** Download directly with your own authenticated accounts and verify licensing before commercial client delivery.

---

## 2. Four Mandatory Gotcha Fixes (ROCm 10.0 & Linux)

1. **Pin `supervision==0.30.0` + `pydeprecate==0.11.0`:**
   - `supervision>=0.31` (e.g., `0.33.4`) removes `sv.ByteTrack` and crashes with `ModuleNotFoundError: No module named 'deprecate'`.
2. **NEVER run `pip install -r FlowHMR/requirements.txt` raw on AMD ROCm:**
   - Upstream hard-pins `torch==2.5.1+cu118` and `numpy<2.0`, destroying your ROCm PyTorch wheel. Install extra deps with `--no-deps` inside an isolated venv (Btrfs reflink clone of your ROCm 10.0 PyTorch venv works cleanly).
3. **Pass `device="cuda:0"` to `FlowHMRLoadModel` (NEVER `"auto"`):**
   - Passing `"auto"` throws `RuntimeError: Expected one of cpu, cuda... at start of device string: auto` inside `_build_engine()`. Under ROCm/HIP, `"cuda:0"` targets AMD GPU `0`.
4. **Do NOT leave moving-camera interval at `1`:**
   - Upstream `--camera pi4 --camera_interval 1` takes **`319.5 s`** on 151 frames (`~220 s` in Pi4!).
   - Passing **`--camera pi4 --camera_interval 5`** cuts runtime to **`89.5 s` (`3.57×` faster)**.
   - Using `ComfyUI-FlowHMR` **`static_camera=True`** runs cold in **`82.2 s` (`3.89×` faster)** and cached 20-step ODE re-runs in **`2.20 s`**.

---

## 3. Step-by-Step Installation (AMD Strix Halo ROCm 10.0)

```bash
# Clone custom node pack into ComfyUI
cd ~/ComfyUI/custom_nodes
git clone https://github.com/Niutonian/ComfyUI-FlowHMR.git

# Install runtime deps WITHOUT overwriting PyTorch ROCm 10.0
pip install --no-deps supervision==0.30.0 pydeprecate==0.11.0 defusedxml==0.7.1 \
  trimesh pyrender pyopengl smplx roma omegaconf hydra-core einops loguru

# Fetch FlowHMR checkpoints, approved SAM 3D Body, and YOLOX-L
mkdir -p ~/ComfyUI/models/flowhmr/{checkpoints,sam-3d-body-dinov3,smplh/neutral,yolox}
huggingface-cli download flowhmr/flowhmr --local-dir ~/ComfyUI/models/flowhmr/checkpoints
huggingface-cli download facebook/sam-3d-body-dinov3 --local-dir ~/ComfyUI/models/flowhmr/sam-3d-body-dinov3
curl -L -o ~/ComfyUI/models/flowhmr/yolox/yolox_l.pth \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth

# Place your MPI Extended SMPL+H neutral/model.npz:
# ~/ComfyUI/models/flowhmr/smplh/neutral/model.npz
```

---

## 4. Golden Profiles & Measured Benchmarks (AMD Strix Halo)

| Profile | Exact Settings | Measured Time | Align / Physics | Peak ΔGTT |
| :--- | :--- | :-: | :--- | :-: |
| **Studio / Tripod Multi-Person (Best)** | `ComfyUI-FlowHMR` · `flowhmr_latest` (GRPO) · `device="cuda:0"` · `static_camera=True` · `steps=20` | **`82.2 s`** cold / **`2.20 s`** cached (151f) | **`8.3 px`** moving / `9.7–10.0 px` static · `12.88 cm/s` skate (`-22.5%` vs base) · `3.67 mm` floor std (`-26.7%`) | `+5.7–6.1 GB` (`0 B` swap) |
| **Handheld / Moving Camera CLI** | `python run_v2m_demo_generation.py --camera pi4 --camera_interval 5 --overwrite clip.mp4` | **`89.5 s`** (vs `319.5 s` at `int=1` — **`3.57×`**!) | Moving camera tracked cleanly | `+6.4 GB` (`0 B` swap) |
| **Open AI-Video → 3D Mocap** | `LTX-2.5` 1088p clip → `ComfyUI-FlowHMR` (`flowhmr_latest`, `static_camera=True`) | **`19.55 s`** (31f) | `29.2 px` moving (`1.32%`) · `0.60 mm` floor std · `2.0 cm/s` skate · `0.44 MB` `.glb` | `+6.13 GB` (`0 B` swap) |
| **Single Still Photo → 3D + 4-Cam** | 1-frame `1024×1344` image → `ComfyUI-FlowHMR` (`flowhmr_latest`) | **`1.94 s`** | Ignored side mirrors · `30.8 px` (`1.82%`) · `0.41 MB` `.glb` | `+6.14 GB` (`0 B` swap) |

### Always Use `flowhmr_latest` (GRPO) Over `flowhmr_base`
Measured identical-seed A/B (`seed=2026`, 151 frames):
- Mean foot skating: `16.61 → 12.88 cm/s` (**`-22.5%`**)
- P90 peak skating: `30.05 → 24.52 cm/s` (**`-18.4%`**)
- Floor height std: `5.01 → 3.67 mm` (**`-26.7%`**)
- Runtime delta: negligible (`2.14 s` vs `2.20 s` cached)

---

## 5. Exporting & Orbiting in Blender 4.5

1. Export rigged `.glb` meshes via `FlowHMRExportGLB` (`0.41–0.54 MB` each).
2. Import into Blender 4.5 (`bpy.ops.import_scene.gltf(filepath=...)`) — multiple performers from the same video align cleanly in shared metric world coordinates.
3. For a clean head-to-toe 180° two-performer orbit: use a `30 mm` camera lens at `5.4 m` radius targeting `min_z + 0.56 * height_span`.
4. Verify clean memory teardown (`cat /sys/class/drm/card*/device/mem_info_gtt_used`): Halo returns cleanly to idle (`0.00 GB` leak, `0.0 MB` swap).

---

## 6. Cropped / Waist-Up Shot Alignment Fix (`4.17×` Tighter Head Lock)

Stock `ComfyUI-FlowHMR/align.py` fits all 23 landmarks even when legs sit completely off-screen (`12/12` off-screen on waist-up shots), pulling the head down by `30–50 px` (and swapping `female/model.npz` alone makes it worse at `+52.6 px`!).

**Fix:** Zero out landmarks with `<25%` in-frame visibility (`0 <= x <= W` and `0 <= y <= H`), boost `w[:5] *= 2.5` (`nose`, `eyes`, `ears`) on half-body crops, and pair with `cfg_scale = 2.0` + gender-matched `SMPL-H` (`female/model.npz` when applicable):
- Measured Head-5 error: `29.11 px → 6.98 px` (`neutral`, `-0.02 px` eye dY) / `7.32 px` (`female`, `11.86 px` Upper-11 — **`2.77×` tighter**).
- Note: `SMPL-H` has **zero jaw/expression joints** — for close-up dialogue acting, use FlowHMR for body+hands and override neck/head/face with a dedicated `FLAME`/`SMIRK`/`ARKit` face tracker.

## 7. When to Use FlowHMR vs. Skip It
- **Best Uses:** (1) Derived 3D control passes (Depth/Normal/Canny from Blender virtual cameras) to direct downstream AI video generators (`LTX-2.5` / `ControlNet` / `Paint a Plate`) with exact choreography & camera motion; (2) single-lens virtual camera re-shoots & indie previs; (3) `1.94 s` single-photo 4-camera pose sheets; (4) floor-grounded humanoid retargeting (`GRPO` `-22.5%` skate).
- **Not Ideal For:** Close-up dialogue face tracking (`SMPL-H` has no face rig), rigid multi-actor/prop contact physics without IK cleanup, or commercial delivery of raw MPI `SMPL-H` meshes without a Meshcapade license.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-16-lab-flowhmr · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-16-lab-flowhmr/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
