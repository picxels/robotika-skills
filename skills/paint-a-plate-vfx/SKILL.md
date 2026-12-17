---
name: paint-a-plate-rocm-vfx
description: Deploy and run AInVFX Paint a plate 1.12.2 (PAINT, CLEAN, LIGHT, FLUID) natively inside ComfyUI 0.49.0+ on AMD Strix Halo (ROCm 10.0 comfy-kitchen HIP backend) or a 96 GB NVIDIA RTX PRO 6000 for 4K plates — including --no-deps ROCm safety, ComfyUI-LTXVideo deps, gated HF setup, and the matte.json 3-mask headless API fix.
---

# AInVFX Paint a plate 1.12.2 — Verified Deployment Playbook (AMD Strix Halo ROCm 10.0 & 96 GB RTX PRO 6000)

First bench-verified native AMD ROCm run of **AInVFX `Paint a plate 1.12.2` (Apache-2.0)** on **AMD Ryzen AI MAX+ 395 Strix Halo (`Radeon 8060S gfx1151`, `128 GB` unified memory, ROCm `10.0.0`, PyTorch `2.13.0+rocm10.0.0`, ComfyUI `0.49.0`, native `comfy-kitchen` HIP backend)**. All 4 VFX tools across all 12 stages passed with `0` CUDA patches, `0 B` swap, and `0.00 GB` post-teardown GTT leak (`69.61 GB` idle baseline → `108.28 GB` peak → `69.61 GB` teardown).

## 1. Quick Stage Timing & Memory Matrix (AMD Strix Halo · 65f @ 24 fps)

| Tool | Stage Breakdown | Total Halo Time | Peak Δ GTT | Verified Quality / Lock |
| :--- | :--- | ---: | ---: | :--- |
| **`PAINT`** (`960×544`) | `FLUX 3 Klein` (`20.0 s`) → `LTX 2.5 Ripple` (`214.2 s`) → `SAM 3.1` (`216.8 s`) → `FitToPlate` (`8.0 s`) | **`7m 39s`** (`459.0 s`) | `+34.57 GB` | Outside `1.70 L1` vs Inside `66.85 L1` |
| **`CLEAN`** (`960×544`) | `FLUX 3 Erase` (`26.0 s`) → `SAM 3.1 Track` (`164.6 s`) → `LTX 2.3 In-Outpaint` (`253.3 s`) → `FitToPlate` (`6.0 s`) | **`7m 30s`** (`449.9 s`) | `+33.78 GB` | Outside `1.69 L1` vs Inside `41.02 L1` |
| **`LIGHT`** (`960×544`) | `FLUX 3 Relight` (`26.0 s`) → `LTX 2.5 Ripple` (`251.6 s`) → `RelightTransfer` (`4.0 s`) | **`4m 42s`** (`281.6 s`) | `+33.78 GB` | Dynamic red bounce; crisp original detail |
| **`FLUID`** (`960×512`) | `LTX 2.5 22B` + `Gemma 4 12B` + `ainvfx-fluid` IC-LoRA (4 flat keyframes → 65f pyro) | **`2m 50s`** (`170.5 s`) | **`+38.67 GB`** | Already crosses `32 GB` RTX 5090 wall! |

- **Hardware Rule of Thumb:** Run `544p–1080p` look-dev and indie compositing locally on **AMD Strix Halo (128 GB)** (or fast `544p` on RTX 5090). For **cinema 4K (`3840×2160 × 121f`)**, skip 32 GB GPUs and use a **96 GB NVIDIA RTX PRO 6000** (`341 s` vs. `>30 min` PCIe offload stall on a 32 GB RTX 5090 per AInVFX README).

---

## 2. Isolated AMD Strix Halo ROCm 10.0 Setup (Zero CUDA Hacks)

```bash
# 1. Create an isolated sandbox (never touches existing ComfyUI or LLM servers)
ROOT=$HOME/robotika-lab/paint-a-plate
mkdir -p "$ROOT" && cd "$ROOT"
git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI/custom_nodes
git clone --depth 1 https://github.com/Lightricks/ComfyUI-LTXVideo.git
git clone --depth 1 https://github.com/AInVFX/ainvfx-paintaplate.git
cd "$ROOT"

# 2. Reuse your ROCm 10.0 PyTorch venv — CRITICAL: ALWAYS use --no-deps!
#    (If your venv links ROCm torch via .pth, omitting --no-deps pulls CUDA wheels!)
source .venv/bin/activate
uv pip install --no-deps \
  comfy-kitchen comfy-aimdo colour-science openimageio OpenEXR opencolorio \
  av diffusers typing-extensions einops safetensors kornia kornia-rs \
  scipy scikit-image torchsde trampoline aiohttp huggingface-hub

# 3. Verify ROCm PyTorch + comfy-kitchen HIP backend before downloading weights
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
# Expected: 2.13.0+rocm10.0.0 ... True

# 4. Accept gated Hugging Face licenses (FLUX.2-klein, Gemma 4, SAM 3.1, ainvfx-fluid)
#    then export your personal HF token (chmod 600 if saved to a file) and pull 15 models (~62 GB)
export HF_TOKEN="hf_your_personal_token_here"
python ComfyUI/custom_nodes/ainvfx-paintaplate/download_models.py --no-upscale

# 5. Launch isolated ComfyUI on localhost:8197 (comfy-kitchen HIP activates automatically)
cd ComfyUI && python main.py --listen 127.0.0.1 --port 8197 --disable-auto-launch
```

Confirm both custom nodes imported cleanly in stdout (`ComfyUI-LTXVideo` ~`2.1 s`, `ainvfx-paintaplate` ~`0.1 s`, `0` import failures).

---

## 3. Critical Pitfalls & Verified Fixes

1. **Accidentally Pulling CUDA `torch` Inside a `.pth` ROCm Venv:**
   - Symptom: `torch.version.hip` becomes `None` or `torch.cuda.is_available()` flips `False` after `uv pip install`.
   - Fix: Delete `.venv/lib/python*/site-packages/{torch*,nvidia*,triton*}` and always pass `--no-deps` when installing pure-Python packages over a `.pth`-shared ROCm stack.
2. **`ComfyUI-LTXVideo` Boot Failure (`ModuleNotFoundError: No module named 'colour'`):**
   - Fix: Install `colour-science` and `openimageio` (plus `OpenEXR`, `opencolorio`, `av`, `diffusers`, `typing-extensions`).
3. **Headless `/prompt` API `IsADirectoryError: .../ComfyUI/input` on `matte.json`:**
   - Cause: `matte.json` exposes **three** `LoadImageMask` slots (`mask`, `prompt`, `seed`). Leaving any of them empty makes ComfyUI resolve `""` to the `input/` directory itself!
   - Fix: Upload your mask PNG via `/upload/image` and populate **all three** `LoadImageMask` slots with that filename, pruning unused optional loader branches (`named` on `PAINT`; `word_masks`, `element`, `plate_masks`, `conditioning` on `CLEAN`).
4. **Brush Outline Literalism in `FLUX 3 Image Klein`:**
   - Symptom: Drawing smooth oval/elliptical fire blobs creates a harsh circular bottom seam on the flames.
   - Fix: Paint **jagged, organic flame silhouettes** and pair with a generous feathered mask (`grow=28`, `feather=20`) so warm bounce light bleeds naturally across adjacent surfaces.
5. **Why You Must Run `FitToPlate` / `RelightTransfer`:**
   - Raw `LTX 2.5` video shots introduce slight grain shimmer across untouched areas. Always chain Stage 3+4 (`SAM 3.1` + `PaintAPlate_FitToPlate` with `keep_untouched=True`, or `PaintAPlate_RelightTransfer` with `radius=1` for `LIGHT`) to lock untouched pixels (`1.69–1.70` H.264 L1).

---

## 4. Cinema 4K Cloud Recipe (96 GB NVIDIA RTX PRO 6000)

For full `3840×2160 × 121` frame plates without hitting the 32 GB RTX 5090 PCIe offload wall:

- **RunPod Interactive GUI:** Deploy a `1× RTX PRO 6000 (96 GB)` ComfyUI pod (`85 GB+` volume), clone `ComfyUI-LTXVideo` + `ainvfx-paintaplate`, install `OpenEXR opencolorio colour-science openimageio av`, export `HF_TOKEN`, and run `python download_models.py` (full `79 GB` including 4K upscalers).
- **Modal Serverless Batch:** Use `gpu="RTX-PRO-6000"` (`96 GB`) with a persisted Modal Volume for the `79 GB` model cache so you only pay per active render second when bursting 4K shots.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-11-30-paint-a-plate-vfx · Raw SKILL.md: https://robotikamagazine.com/issues/2026-11-30-paint-a-plate-vfx/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
