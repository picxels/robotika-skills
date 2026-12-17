---
name: direct3d-v3-rocm-comfyui
description: Deploy and run DreamTech Direct3D-V3 1.1 (100% MIT) natively inside built-in ComfyUI 0.48.0+ nodes on AMD Strix Halo (ROCm 10.0) or NVIDIA RTX 5090 — zero CUDA C++ extensions, plus 5-line ROCm SDPA shim for VecShape coarse mesh generation and watertight hole-filling for 3D printing.
---

# DreamTech Direct3D-V3 1.1 — Verified Deployment Playbook (AMD Strix Halo ROCm & RTX 5090)

Verified live on **AMD Ryzen AI MAX+ 395 Strix Halo (`Radeon 8060S gfx1151`, 128 GB unified, ROCm `10.0.0`, PyTorch `2.13.0+rocm10.0.0`, ComfyUI `0.48.0` commit `6ad0654`)** co-resident beside an active `69.61 GB` LLM server (`0 B` swap, `0.00 GB` post-teardown GTT leak).

## 1. Quick Decision Matrix

| Goal / Hardware | Recommended Weights | Measured Strix Halo Time (Kiri-9) | Peak Δ GTT |
| :--- | :--- | ---: | ---: |
| Fast pose / seam check | `direct3d_v3_1.1_512_bf16.safetensors` | `36.0 s` (`425K` tris) | `+5.44 GB` |
| Daily high-detail production | `v1.1 512 → 1024 bf16` | `114.1 s` (`1.68M` tris) | `+9.10 GB` |
| Flagship fine-art / macro print (16+ GB) | `v1.1 512 → 1024 → 1536 bf16` | `396.4 s` (`3.75M` tris) | `+13.17 GB` |
| Full `1536³` on 12–16 GB GPUs | `v1.1 512 → 1024 → 1536 int8_convrot` | `436.5 s` (`3.75M` tris) | **`+9.14 GB` (`-30.6%`)** |

- **Always use a Camera-Space Surface Normal Map** (or matte white clay render) with clean RGBA alpha transparency as `front_image`. **Never feed shiny metallic/chrome color photos** — dark specular reflection streaks trick the voxel SDF into carving physical slits into the geometry.
- **Pure geometry output:** Direct3D-V3 1.1 emits untextured `.glb` meshes. Pair with Blender/Substance or Hunyuan3D-Paint if you need color textures.

---

## 2. Isolated AMD Strix Halo ROCm 10.0 Setup (Zero Custom Nodes)

```bash
# 1. Isolated workspace (never mutates system Python or existing servers)
ROOT=$HOME/robotika-lab/direct3d-v3
mkdir -p "$ROOT" && cd "$ROOT"
git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git

# 2. Download official 100% MIT checkpoints from Comfy-Org/Direct3D-v3
mkdir -p ComfyUI/models/clip_vision ComfyUI/models/diffusion_models
curl -L -o ComfyUI/models/clip_vision/dino_v3_vit_h_bf16.safetensors \
  https://huggingface.co/Comfy-Org/Direct3D-v3/resolve/main/split_files/clip_vision/dino_v3_vit_h_bf16.safetensors

# Use bf16 on Strix Halo / 24-32 GB GPUs (+10% faster on ROCm); swap to int8_convrot on 12-16 GB cards
for res in 512 1024 1536; do
  curl -L -o "ComfyUI/models/diffusion_models/direct3d_v3_1.1_${res}_bf16.safetensors" \
    "https://huggingface.co/Comfy-Org/Direct3D-v3/resolve/main/split_files/diffusion_models/direct3d_v3_1.1_${res}_bf16.safetensors"
done

# 3. Install ComfyUI pure-Python deps into your ROCm PyTorch venv (never overwrite ROCm torch!)
source .venv/bin/activate
uv pip install comfy-kitchen comfy-aimdo kornia kornia-rs trimesh pygltflib \
  scipy scikit-image torchsde trampoline einops safetensors aiohttp pyyaml tqdm

# 4. Launch isolated headless ComfyUI on localhost:8196
cd ComfyUI
python main.py --listen 127.0.0.1 --port 8196 --disable-auto-launch
```

---

## 3. Optional Stage-1 Coarse Mesh (`DreamTechAI/VecShape`) on AMD ROCm

`VecShape` generates an aligned Y-up `[-1, 1]` coarse `.obj` from a single RGBA image. It imports `flash_attn_func` in only two files — shim it natively to PyTorch ROCm SDPA in 5 lines:

```bash
cd "$ROOT"
git clone --depth 1 https://github.com/DreamTechAI/VecShape.git
uv pip install --no-deps -e ./VecShape
uv pip install lazy_loader pyfqmr timm opencv-python-headless

# Write 5-line ROCm SDPA flash_attn shim into venv site-packages
python - << 'PY'
import pathlib, site
shim = """import torch.nn.functional as F

def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        dropout_p=dropout_p, is_causal=causal, scale=softmax_scale,
    )
    return out.transpose(1, 2).contiguous()
"""
(pathlib.Path(site.getsitepackages()[0]) / "flash_attn.py").write_text(shim)
print("Installed ROCm flash_attn SDPA shim.")
PY
```

Run `VecShape` (including the `transformers` v5 `use_kernels=False` guard when the optional `kernels` package isn't installed):

```python
from transformers import AutoModel
_orig = AutoModel.from_pretrained
AutoModel.from_pretrained = lambda *a, **kw: _orig(*a, **{**{"use_kernels": False}, **kw})

from vecshape import VecShapePipeline
pipe = VecShapePipeline.from_pretrained("wushuang98/VecShape").to("cuda")
mesh = pipe(image="input_rgba.png", num_latents=4096, num_inference_steps=50, guidance_scale=5.0)
mesh.save_obj("ComfyUI/input/3d/coarse.obj")
```

*(License note: Direct3D-V3 1.1 is 100% MIT; VecShape is dual-licensed `MIT AND LicenseRef-Tencent-Hunyuan-FlashVDM`. Any aligned Y-up `.obj`/`.glb` works with Direct3D-V3.)*

---

## 4. Exact ComfyUI API Graph (`512 → 1024 → 1536`) & Headless Gotchas

Two critical rules when automating ComfyUI `0.48.0+` over `/prompt`:
1. **`Load3D.inputs.image` MUST be a dict** (`{"image": fn, "mask": fn, "normal": fn, "recording": "", "camera_info": {}}`) — a plain filename string raises `TypeError: string indices must be integers, not 'str'`.
2. **Stages `1024` and `1536` use `Direct3DV3UpsampleStage`** (reusing cached DINOv3 conditioning from `positive`), NOT `Direct3DV3Conditioning`.

```python
# Minimal verified node wiring for 512 -> 1024 -> 1536 cascade:
# Node 1: LoadImage(image="subject_normal_rgba.png")
# Node 2: InvertMask(mask=["1", 1])
# Node 3: Load3D(model_file="3d/coarse.obj", image={"image": img, "mask": img, "normal": img, "recording": "", "camera_info": {}}, width=1024, height=1024)
# Node 4: Get3DComponents(model_3d=["3", file3d_idx])
# Node 5: CLIPVisionLoader(clip_name="dino_v3_vit_h_bf16.safetensors")
# Node 6: Direct3DV3Conditioning(clip_vision=["5", 0], resolution="512", mesh=["4", mesh_idx], front_image=["1", 0], front_mask=["2", 0])
# Stage 512: UNETLoader -> CFGOverride(cfg=4.0, start_percent=0.1, end_percent=0.9) -> KSampler(steps=15, cfg=1.0, sampler_name="lcm", scheduler="simple")
# Stage 1024: Direct3DV3UpsampleStage(positive=["6", 0], samples=["9", 0], resolution="1024") -> UNETLoader(1024) -> CFGOverride -> KSampler
# Stage 1536: Direct3DV3UpsampleStage(positive=["12", 0], samples=["15", 0], resolution="1536") -> UNETLoader(1536) -> CFGOverride -> KSampler
# Output: Direct3DV3Decode(samples=["21", 0]) -> SaveGLB(mesh=["22", 0], filename_prefix="3d/sculpt_1536")
```

---

## 5. Watertight 3D-Printing Repair (`Direct3DV3Decode` Hole-Fill)

ComfyUI's pure-PyTorch `Direct3DV3Decode` skips DreamTech's C++ hole-filler (`969` open edges observed on a `3.75M`-triangle `1536` statue). Seal any 1-voxel pinholes cleanly before slicing:

```python
import trimesh
m = trimesh.load("sculpt_1536.glb", force="mesh")
m.merge_vertices()
trimesh.repair.fill_holes(m)
trimesh.repair.fix_normals(m)
m.export("sculpt_1536_watertight.glb")
```

## 6. RunPod 1× RTX 5090 (32 GB) Quickstart

1. Deploy a **ComfyUI** pod on **1× RTX 5090 (32 GB)** and `git pull` ComfyUI to `0.48.0+`.
2. Download `dino_v3_vit_h_bf16.safetensors` into `models/clip_vision/` and `direct3d_v3_1.1_{512,1024,1536}_bf16.safetensors` into `models/diffusion_models/` from `Comfy-Org/Direct3D-v3`.
3. Drop your coarse `.obj` into `input/3d/` and your RGBA surface normal map into `input/`, run the `512 → 1024 → 1536` cascade (15 steps `lcm/simple`, `CFGOverride 4.0`), and export straight to Blender.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-14-lab-direct3d-v3 · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-14-lab-direct3d-v3/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
