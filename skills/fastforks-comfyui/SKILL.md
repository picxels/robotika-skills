---
name: fastforks-comfyui-amd-halo
description: Install and run fastforks-core 0.4.1 (602 vision models across 20 tasks — BiRefNet matting, Depth Anything, MoGe-2 MIT normals, Video Depth Anything, MediaPipe Face/Hands, DWPose, Big-LaMa inpaint, RIFE 4.26, Real-ESRGAN, AnyLine) natively on AMD Strix Halo ROCm 10.0 or NVIDIA RTX GPUs with strict commercial-safe licensing and SHA-256 hygiene.
---

# FastForks (`kleinicke/fastforks` 0.4.1) — Production Lab Playbook

Verified live across **16 vision models + 3 full video pipelines** on AMD Ryzen AI MAX+ 395 Strix Halo (`128 GB` unified, Radeon 8060S `gfx1151`, `ROCm 10.0.0`, `PyTorch 2.13.0+rocm10.0.0`, `0 B` swap).

## 1. Safe Installation (Protect ROCm PyTorch!)

Never run bare `pip install fastforks` inside a ROCm venv (it pulls default CPU/CUDA `torch`). Install with `--no-deps`:

```bash
pip install --no-deps fastforks-core platformdirs laspy lazrs isal

# Official ComfyUI node pack (includes commercial_only filter)
cd ~/ComfyUI/custom_nodes
git clone --depth 1 https://github.com/kleinicke/fastforks.git fastforks-repo
ln -sfn "$PWD/fastforks-repo/integrations/comfyui" "$PWD/fastforks"

# Enforce strictly commercial-safe models (576 / 602):
FASTFORKS_COMMERCIAL_ONLY=1 python ~/ComfyUI/main.py --listen 127.0.0.1 --port 8188
```

## 2. Backend Behavior (`AMD ROCm` vs. `NVIDIA CUDA`)

- **AMD Strix Halo (`ROCm 10.0`):** `mode="auto"` cleanly detects `torch.version.hip` and runs GPU **`portable float16`** — still **`2.24×–5.27×` faster than legacy FP32 PyTorch plugins** (`MoGe-2` `1515→287 ms` = `5.27×`; `DA-V2-L` `744→144 ms` = `5.16×`; `Metric3D` `1534→366 ms` = `4.19×`; `BiRefNet` `854→263 ms` = `3.25×`; `Real-ESRGAN 4×` `665→297 ms` = `2.24×`).
- **NVIDIA RTX 30/40/50 (`sm_80+`, driver `570+`):** `mode="auto"` automatically activates custom CUDA kernels on **600 / 602 models** (median `1.6×` over portable FP16, up to `11×–29×` vs. legacy plugins).

## 3. Commercial-Safe Golden Models (Verified on AMD Halo FP16)

| Task | Golden Commercial-Safe Model | License | Halo Median | Throughput | Peak ΔGTT | Avoid for Commercial |
| :--- | :--- | :--- | :-: | :-: | :-: | :--- |
| **Studio Cutout** | `birefnet` / `ben2` | MIT | `264 ms` / `231 ms` | `3.8` / `4.3 fps` | `1.76` / `1.41 GB` | `rmbg-2.0` (`CC-BY-NC-4.0`) |
| **Live Video Matting** | `birefnet-lite` | MIT | `130 ms` (`720p` vid: `7.77 fps`) | `7.7 fps` | `744 MB` | — |
| **Fast Depth** | `depth-anything-v2-s` | Apache-2.0 | `23.2 ms` | `43.0 fps` | `357 MB` | `depth-anything-v2-l` / `da3-large-1.1` (`CC-BY-NC`) |
| **Temporal Video Depth** | `video-depth-anything-s` | Apache-2.0 | `8.15 s` (`25f 1088p`) | `3.07 fps` | `0.90 GB` | Frame-by-frame flickering depth |
| **Depth + Surface Normals** | `moge-2-vitl-normal` | MIT | `286 ms` | `3.50 fps` | `1.48 GB` | `metric3d-vit-large` (`LicenseRef-none` weights) |
| **Hero Face Tracking (478pt)** | `mediapipe-face-landmarker` | Apache-2.0 | `7.04 ms` | `142.1 fps` | `96 MB` | — |
| **Hand Tracking (21pt)** | `mediapipe-hand-landmarker` | Apache-2.0 | `9.13 ms` | `109.5 fps` | `340 MB` | Needs tight human-skin crops (`0` pts on chrome/wide!) |
| **Wholebody Pose (133pt)** | `dwpose-l-384` | Apache-2.0 | `9.48 ms` | `105.5 fps` | `178 MB` | Requires person `boxes=[P, 4]` input |
| **Clean-Plate Inpaint** | `big-lama` | Apache-2.0 | `570 ms` (`1088p`) | `1.76 fps` | `1.43 GB` | — |
| **2× Frame Interpolation** | `rife-4.26` | MIT | `54.1 ms` (`25→49f`: `1.64 s`) | `18.5 fps` | `914 MB` | — |
| **4× Upscaling** | `realesrgan-x4plus` | BSD-3 | `298 ms` (`→1088p`) | `3.35 fps` | `483 MB` | — |
| **ControlNet Lineart** | `anyline` | MIT / OpenRAIL | `61.3 ms` (`1344p`) | `16.3 fps` | `580 MB` | Check OpenRAIL terms per use case |

## 4. Gotchas & Security Rules
- **License Firewall:** `fastforks` blocks `CC-BY-NC` / un-licensed weights by default (`LicenceError`). Set `FASTFORKS_NONCOMMERCIAL=1` *only* for non-commercial R&D; set `FASTFORKS_COMMERCIAL_ONLY=1` for production servers.
- **SHA-256 Supply-Chain Guard:** Never bypass `WeightsHashError` (caught live on Google Drive `deim-s-coco`); switch to a Hugging Face-hosted detector (`rtdetrv2-s-coco`).
- **Mirror Reflections in Matting:** `birefnet` and `ben2` cut out full-body mirror reflections along with the subject — add a foreground point prompt via `FastforksSegment` (`SAM 2`) to exclude reflections.
- **Hybrid Mocap Chain:** Pair `ComfyUI-FlowHMR` (Issue #027) body+hands with `mediapipe-face-landmarker` (`7.04 ms`, 478 3D face landmarks) for close-ups, and feed `video-depth-anything-s` + `moge-2-vitl-normal` + `big-lama` clean plates into `LTX-2.5` or `Paint a Plate`.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-11-fastforks-comfyui · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-11-fastforks-comfyui/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
