---
name: visual-finisher-comfyui
description: "Lab-verified setup, RTX 5090 benchmarks, 20,000-image gallery scaling, and production fixes for Visual Finisher v3.21 in ComfyUI — including disarming the +8–11 GiB person-seg VRAM spike, hidden blonde ADetailer prompts, symlink blind spots, and RunPod/headless HTTP 403/400 traps."
---

# Visual Finisher v3.21 ComfyUI Single-Panel Studio Playbook (Issue #051)

Verified on **NVIDIA RTX 5090 (32 GB GDDR7 · CUDA 13.0 · PyTorch `2.11.0+cu130` · ComfyUI `v0.49+`)** against `flynbird-cyber/Visual-Finisher` **`v3.21 Patch 1` (`97b5c15`, `GNU AGPL-3.0`)** across a **20,550-image filesystem restore benchmark** and **18 controlled SDXL + 2x Hires + 8-Slot ADetailer renders** (`0.0 MiB` post-exit VRAM leak).

## 1. Verified Repository, Required & Optional Packages

| Component | Source URL | Size | Role |
| --- | --- | --- | --- |
| **Visual Finisher v3.21 Patch 1** | `https://github.com/flynbird-cyber/Visual-Finisher` | `~650 KB` (`357 KB` `studio.js`) | 9 `RestoreStudio*` lazy-stage nodes + `/restore-studio/v04/*` gallery/style server + single-panel UI |
| **ComfyUI-Impact-Pack + Subpack** | `https://github.com/ltdrdata/ComfyUI-Impact-Pack` & `ComfyUI-Impact-Subpack` | Code only | Optional (`FaceDetailer` + `UltralyticsDetectorProvider`); auto-bypassed by `guard_missing_packages` if absent |
| **comfyui-dynamicprompts** | `https://github.com/adieyal/comfyui-dynamicprompts` | Code only | Optional (`DPRandomGenerator`); auto-bypassed if absent |
| **Ultralytics ADetailer Weights** | `https://huggingface.co/Bingsu/adetailer` | `148 MB` total (`4` `.pt` files) | `bbox/face_yolov8m.pt` (`50 MB`), `bbox/hand_yolov8s.pt` (`22 MB`), `segm/person_yolov8m-seg.pt` (`53 MB`), `segm/deepfashion2_yolov8s-seg.pt` (`23 MB`) |
| **TAESDXL Live Preview Decoder** | `https://huggingface.co/madebyollin/taesdxl` | `9.4 MB` | Enables `/preview-options` `"taesdxl": true` live stage previews inside the panel |
| **SDXL Base Checkpoint** | e.g. `SG161222/RealVisXL_V5.0` (`RealVisXL_V5.0_fp16.safetensors`) | `6.46 GiB` | Bundled JSON hardcodes `zavychromaxl_v100.safetensors` — re-select your installed SDXL checkpoint in the top panel bar |

## 2. Measured NVIDIA RTX 5090 Benchmarks

### A. Generation, 2x Hires Fix & 8-Slot ADetailer Matrix (`RealVisXL V5.0 FP16`)

| Mode | Resolution | Wall Time (Warm) | Peak GPU VRAM | Delta VRAM | Verdict |
| --- | --- | --- | --- | --- | --- |
| **Zero-Plugin Auto-Bypass (Cold)** | `1360x768` | **`5.19 s`** | `14.11 GiB` | `+9.33 GiB` | **PASS** — dynamically strips missing `FaceDetailer` & `DPRandomGenerator` |
| **Base SDXL (47 steps, FreeU V2)** | `1360x768` | **`4.69 s`** (`6.16 s` cold) | `14.14 GiB` | `+2.69 GiB` | Fast base render; distant ~85 px eyes need face pass |
| **Base + Tuned Slots 1–2 (`face` + `hand`)** | `1360x768` | **`6.66 s`** | `14.46 GiB` | `+2.69 GiB` | **2.07x faster** than stock Slots 1–4; preserves makeup & chrome |
| **Base + Stock Slots 1–4 (Bundled Default)** | `1360x768` | `13.77 s` | `14.43 GiB` | `+2.97 GiB` | **FAIL** — overwrites character identity, chrome & `04 Anime` |
| **2x Auto Hires (`denoise=0.10` stock / `0.28` tuned)** | `2720x1536` | **`13.28 s` / `12.45 s`** | `14.46 GiB` | `+2.66 GiB` | Uses `VAEEncodeTiled` / `VAEDecodeTiled` (`512 px`); bump `denoise` to `0.28` |
| **2x Hires + Tuned Slots 1–2 (`denoise=0.32–0.34`)** | `2720x1536` | **`13.91–14.04 s`** | **`14.49 GiB`** | **`+2.69 GiB`** | **RECOMMENDED WINNER** — sharp eyes + intact chrome, fits **16 GB GPUs** |
| **2x Hires + Stock Slots 1–4 (Bundled Trap)** | `2720x1536` | `28.95–31.77 s` | **`22.46 GiB`** | **`+10.66 GiB`** | **TRAP** — `+8.0 GiB` untiled `person-seg` spike + `1024 px` downscale blur |
| **2x Hires + All 8 ADetailer Slots (`1–8` ON)** | `2720x1536` | `38.72 s` | `22.46 GiB` | `+10.66 GiB` | Full 8-slot sequential ceiling |
| **Gallery Restore (`RestoreStudioSource`) -> 2x Post** | `2048x2688` | `24.34 s` | **`25.90 GiB`** | **`+14.09 GiB`** | Skips base `KSampler`; hits `25.90 GiB` if full-frame untiled crop runs (**OOMs 24 GB!**) |

### B. 20,000-Image Gallery & HTTP Route Telemetry (Zero Checkpoint Needed)

- **Batch 20,000-Image Scan (`GET /restore-studio/v04/images?count=20000`):** **`742.9 ms` median** (`732.4–760.4 ms` across 5 runs, `6,700` PNG + `6,700` JPG + `6,600` WebP across 20 subfolders). `count > 20000` returns `HTTP 400` (`"Count must be between 1 and 20,000"`).
- **Streaming NDJSON Scan (`progress=1`, 158 chunks of 128):** `739.0 ms` time-to-first-chunk, **`1,670.7 ms` total (`2.25x` slower)** because `available()` re-opens every file a second time for 12-byte magic-header verification (`readable_image()`).
- **On-the-Fly `240x240` LANCZOS WebP (`q=76`) Thumbnails:** **`7.47 ms`** single (`18,598 B`), **`29.98 ms`** for a 20-thumbnail gallery page (8-way concurrent).
- **PNG Metadata Read (`/restore-studio/v04/metadata`):** **`1.77 ms`** (extracts `parameters` and ComfyUI `prompt` iTXt chunks).
- **Automatic1111 `styles.csv` Import (`/restore-studio/v04/style-library`):** **`3.21 ms`** for 250 styles (UTF-8 BOM, quoted commas, multiline prompts, and duplicate names preserved).

## 3. Five Critical Traps & Exact Fixes

1. **Disarm Bundled Slots 1–4 Immediately (Hidden Prompts + `+8.0–11.4 GiB` VRAM Spike):**
   - `workflows/Visual_Finisher_SDXL_Advanced.json` enables **Slots 1–4 (`denoise=0.50`)** by default with hardcoded human prompts:
     - Slot 1 (`face_yolov8m.pt`): `"close-up portrait of a beautiful adult woman's face, wavy blonde hair, detailed blue eyes..."`
     - Slot 2 (`hand_yolov8s.pt`): `"detailed realistic female hand, five fingers... natural skin texture"`
     - Slot 3 (`person_yolov8m-seg.pt`): `"full body photograph of a beautiful adult woman... smooth natural skin texture"`
     - Slot 4 (`deepfashion2_yolov8s-seg.pt`): `"detailed realistic clothing, high quality fabric texture..."`
   - Because Slots 3–4 run *after* Slots 1–2 with `max_size=1024` and untiled `FaceDetailer` VAE passes, they downscale 2K bodies back to `1024 px`, sand off metallic/chrome reflections, melt `02 Watercolor` and `04 Anime` styles into uncanny 3D skin, double runtime (`13.91 s -> 31.77 s`), and spike VRAM to **`22.46–25.90 GiB`**.
   - **Fix:** Uncheck **Slots 3 & 4**, clear **Slots 1 & 2** `positive text` / `negative text` boxes (empty boxes automatically inherit your main prompt via `RestoreStudioDetailPrompt.encode()`!), lower Slot 1–2 `denoise` to **`0.30–0.35`**, click **Apply** on each edited tab, and save a clean copy of the workflow.
2. **Raise Auto Hires `Denoise` from `0.10` to `0.25–0.30`:**
   - Stock Hires fix runs `ImageScaleBy (lanczos, 2x)` + `VAEEncodeTiled (512)` + 10 steps at `denoise=0.10`, which adds almost no new micro-texture over bicubic resize (`laplacian_var 38.38`). Bumping Hires `Denoise` to **`0.28`** runs in identical time (`12.45 s`) and adds crisp skin/metal detail.
3. **Cloud / RunPod / Tailscale `HTTP 403 Forbidden` & Headless Linux `HTTP 400` Tk Crash:**
   - `__init__.py:local_folder_request()` returns **`HTTP 403 Forbidden`** (`"Open ComfyUI on the computer where it runs to choose a local folder."`) on `/choose-folder`, `/style-library`, and `/support-memos` whenever `request.remote` or `Host` is not `127.0.0.1` / `localhost` (`*.proxy.runpod.net`, LAN IPs, Tailscale).
   - Even over `127.0.0.1`, clicking `Choose Source Folder…` or `User folder` on headless Linux (`$DISPLAY` unset) spawns `tkinter` and fails with **`HTTP 400`** (`{"error": "The local folder chooser could not open on the ComfyUI computer."}`).
   - **Fix:** Pre-register external image directories via the undocumented **`RESTORE_STUDIO_IMAGE_ROOTS`** environment variable (`os.pathsep`-separated absolute paths, exposed as `folder-1`, `folder-2` in `/roots`), keep styles/memos in the default `ComfyUI/user/default/Visual-Finisher/` directory, and use SSH port-forwarding (`ssh -L 8188:127.0.0.1:8188 user@host`) so browser requests arrive at `http://127.0.0.1:8188`.
4. **Never Symlink Archive Folders Into `ComfyUI/output`:**
   - `inside()` and `scan()` enforce `not path.is_symlink()` (`followlinks=False`). Symlinked subfolders inside `ComfyUI/output` silently return **`0` images** during recursive gallery scans and throw `HTTP 400` (`{"error": "Symbolic links are not followed"}`) if queried directly. Always pass external mounts through `RESTORE_STUDIO_IMAGE_ROOTS`.
5. **Strict 3-Column Automatic1111 `styles.csv` Validation (`{"problem": 436}`):**
   - `style_library.py:pairs()` enforces exact header `name,prompt,negative_prompt` and `zip(COLUMNS, row, strict=True)`. Any row missing a trailing comma for an empty `negative_prompt` (e.g. `MyStyle,"prompt"` instead of `MyStyle,"prompt",`) aborts the entire import with `{"problem": 436}`.

## 4. Copy-Paste Headless / Workstation Install & Launch

```bash
# 1. Install Visual Finisher v3.21 + optional detailer/dynamic-prompt nodes
cd ComfyUI/custom_nodes
git clone https://github.com/flynbird-cyber/Visual-Finisher.git
git clone https://github.com/ltdrdata/ComfyUI-Impact-Pack.git
git clone https://github.com/ltdrdata/ComfyUI-Impact-Subpack.git
git clone https://github.com/adieyal/comfyui-dynamicprompts.git

pip install opencv-python-headless scipy pyyaml matplotlib piexif scikit-image \
  dill dynamicprompts segment-anything ultralytics GitPython
cd ../..

# 2. Download Ultralytics detectors + TAESDXL live preview decoder (158 MB total)
mkdir -p ComfyUI/models/ultralytics/bbox ComfyUI/models/ultralytics/segm ComfyUI/models/vae_approx
curl -sSL -o ComfyUI/models/ultralytics/bbox/face_yolov8m.pt \
  https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt
curl -sSL -o ComfyUI/models/ultralytics/bbox/hand_yolov8s.pt \
  https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8s.pt
curl -sSL -o ComfyUI/models/ultralytics/segm/person_yolov8m-seg.pt \
  https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8m-seg.pt
curl -sSL -o ComfyUI/models/ultralytics/segm/deepfashion2_yolov8s-seg.pt \
  https://huggingface.co/Bingsu/adetailer/resolve/main/deepfashion2_yolov8s-seg.pt
curl -sSL -o ComfyUI/models/vae_approx/taesdxl_decoder.safetensors \
  https://huggingface.co/madebyollin/taesdxl/resolve/main/diffusion_pytorch_model.safetensors

# 3. Pre-register external archive directories WITHOUT symlinks or tkinter dialogs
export RESTORE_STUDIO_IMAGE_ROOTS="/path/to/archive_one:/path/to/archive_two"

# 4. Launch bound to 127.0.0.1 (on remote Linux/RunPod, connect via: ssh -L 8188:127.0.0.1:8188)
python ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-21-lab-visual-finisher-comfyui · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-21-lab-visual-finisher-comfyui/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
