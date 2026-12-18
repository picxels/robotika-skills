---
name: talkinghead-browser-avatar
description: Reproducible dual-bench (RTX 5090 TensorRT/CUDA + AMD Strix Halo ROCm/Chromium WebGPU) recipe and strict forensic QC guardrails for Ampixa/talkinghead (173–248 MB Apache-2.0) — forcing head_motion=0.0, emotion=None, renderer="full" on medium shots so outputs pass visual QA.
version: 2.0.0
issue: "#038"
tested_on: "RTX 5090 Workstation (32 GB Blackwell sm_120, PyTorch 2.14.1+cu130, TensorRT 11.5.0.63) + AMD Strix Halo (128 GB unified, Radeon 8060S gfx1151, PyTorch 2.13.0+rocm10.0.0, Chromium 150 RADV Vulkan WebGPU)"
license: "Apache-2.0 (code + Hugging Face weights ampixa/talkinghead)"
score: "5.8/10"
---

# `Ampixa/talkinghead` — Dual-Bench Production Playbook & Forensic QC Guardrails

> **HONEST QC WARNING (`5.8 / 10`):** Out of the box, **`Ampixa/talkinghead` FAILS visual QA in 6 of 8 advertised modes** (shipping Python default `head_motion=1.0`, `head_motion=1.5`, all `7` scripted gestures, all `8` emotion presets, experimental video dubbing, and the shipping browser WebGPU UI) due to 2D paste-back bobblehead neck shear (`seam_cliff 13.5–19.2`), sustained blur melt (`80.8%–88.7%`), jaw-lock bugs, or lip-audio desync (`corr 0.10–0.11`).
>
> **THE ONE PASSING RECIPE:** Always hard-code **`head_motion=0.0, emotion=None, renderer="full", network_backend="onnx"`** on **medium-framed, closed-mouth portraits**. In that narrow lane it clears our 3-layer forensic QA (`96.9%–98.3%` sustained sharpness, `1.1–2.0` crown drift, `0.465–0.520` lip-audio correlation) in **`1.63–4.88 s`** on RTX 5090 or **`12.3–25.9 s`** on AMD Strix Halo.

---

## 1. Verified Mode-by-Mode Forensic QC Matrix (`scripts/qa-video.py` + Hostile Critic)

Every rendered MP4 was audited at full 25 fps with deterministic sharpness (`p05` & `min` Laplacian variance vs frame 0), hairline/crown drift (`crown_p95`), horizontal paste-back seam cliff (`seam_cliff`), 25 fps acceleration (`vel_max` / `accel_max`), audio-lip correlation (`corr`), 2× zoomed worst-frame `×5` warp heatmaps, and 80 ms micro-strips:

| Mode / Configuration | QC Verdict | `p05` / `min` Sharpness | `crown_p95` / `seam` | `vel_max` / `corr` | Observed Result |
| --- | --- | --- | --- | --- | --- |
| **`head_motion=0.0, emotion=None, full`** — Studio medium (`cover_locked_full`) | **PASS** *(caveat)* | **`98.0%` / `96.2%`** | `1.1` / `7.6` | `1.6` / **`0.507`** | Clean lips, natural blink, zero neck float; torso stays 100% frozen; minor brief silence-lag (`m=6.4`). |
| **`head_motion=0.0, emotion=None, full`** — Frontal medium (`crimson_locked_full`) | **PASS** *(caveat)* | **`98.3%` / `96.8%`** | `2.0` / `10.8` | `2.2` / **`0.465`** | Razor-sharp eyelashes & chrome neck; clean localized lip sync; static shoulders. |
| **`head_motion=0.0, emotion=None, full`** — 3/4 medium (`saturn3q_locked_full`) | **PASS** *(caveat)* | **`96.9%` / `94.4%`** | `1.4` / `8.8` | `1.9` / **`0.520`** | Rescued from `86.5%` moving-head FAIL to clean PASS once locked to `0.0`. |
| **`head_motion=0.0, emotion=None, full`** — Tight close-up (`vera9_locked_full`) | **WARN** | `94.8%` / `83.9%` | `0.7` / `6.7` | `2.0` / `0.169` | Zero head float, *but* tight crop exposes SPADE's waxy ceiling + uneven blink recovery at `3.28 s`. |
| **`head_motion=0.25`** (`cover_motion025_full`) | **WARN** | `97.7%` / `96.6%` | **`4.4`** / `1.5` | `1.6` / `0.493` | Even 25% sway already detaches hairline/bangs above the frozen torso; strictly worse than `0.0`. |
| **Shipping Default `head_motion=1.0`** (`cover-android-speak-v2`) | **FAIL** | `95.8%` / `93.8%` | **`14.5` / `13.5`** | **`5.3`** / `0.337` | Instant bobblehead detachment by `0.64 s`, giraffe-neck stretch, temporal wobble (`accel 6.0`). |
| **`head_motion=1.5`** (`head_1.5_auto`) | **FAIL** | **`89.9%` / `88.7%`** | **`15.2` / `16.0`** | **`5.0`** / `0.314` | Sustained blur melt + severe vertical neck shear against frozen collar (`10.32 s`). |
| **`7 scripted gestures`** (`nod`/`shake`/`tilt`/`look_*`) | **FAIL** | **`87.8%` / `86.4%`** | **`15.3` / `19.2`** | **`6.6`** / **`0.100`** | Total 5/5 QA collapse: lateral face smear on turns (`6.80 s`), `accel 10.1` whiplash, broken lip sync. |
| **`8 emotion presets`** (`happy` + 6 moods) | **FAIL** | `95.0%` | `3.4` / `9.3` | `2.8` / **FAIL** | `happy` jams mouth half-open showing teeth across silence; `angry/sad/surprise/fear/disgust/contempt` are flat placebos. |
| **`video dubbing`** (`Avatar("clip.mp4").speak(...)`) | **FAIL** | **`87.2%` / `80.8%`** | `19.3` / `11.6` | **`6.9`** / **`0.110`** | Preserves LongCat shoulders (`4.70 s` RTX 5090), *but* wide vowels gape into dark caverns (`4.20 s`), teeth smear, eyes droop (`8.92 s`), desynced lips. |
| **`browser WebGPU` (upstream UI)** (`vera9_browser_webgpu`) | **FAIL** | `82.1%` min | **`15.4` / `10.2`** | `3.6` / `0.253` | Shipping browser UI leaves head motion enabled -> milky blur melt (`3.24 s`) + asymmetric lazy-eye blink squint. |

---

## 2. Measured Dual-Bench Performance Ledger (Zero Memory Leak on Both)

| Bench & Runtime | Mode | Synthetic `device_report` | Warm End-to-End `speak()` | Peak Memory | Notes |
| --- | --- | --- | --- | --- | --- |
| **RTX 5090 (32 GB · CUDA 13.0 · TRT 11.5)** | `realtime` + **TensorRT** | **`2.6 ms/f` (`385 fps`)** | **`5.0 ms/f` (`1.63 s` wall / `9.84 s` clip)** | `~1.4 GB` VRAM | `46.61 s` one-time engine build; `45.11 dB` PSNR vs CUDA. |
| **RTX 5090 (32 GB · CUDA 13.0)** | `realtime` (PyTorch CUDA) | **`4.9 ms/f` (`204 fps`)** | `6.9–9.1 ms/f` (`2.11–3.24 s` wall) | `1.17–1.67 GB` VRAM | Zero TRT compile; `+0.0000 GB` post-exit leak. |
| **RTX 5090 (32 GB · CUDA 13.0)** | **`full` SPADEDecoder** *(Recommended)* | **`11.6 ms/f` (`86 fps`)** | **`13.3–14.6 ms/f` (`3.68–4.88 s` wall)** | `2.26–2.77 GB` VRAM | Nearly `3×` faster than real-time — always use `full` on RTX 5090. |
| **Threadripper 9970X (CPU)** | `onnx-cpu` | `158.0 ms/f` (`6.3 fps`) | — | CPU RAM | Slow fallback. |
| **AMD Strix Halo (128 GB · ROCm 10.0)** | `realtime` (`net="onnx"`) | **`30.9 ms/f` (`32.4 fps`)** | **`37.7–40.8 ms/f` (`12.29–13.49 s` wall)** | `+1.75 GB` ΔGTT | `net="onnx"` cuts init `41×` (`60.4 s -> 0.8–2.1 s`) & motion `40×`. |
| **AMD Strix Halo (128 GB · ROCm 10.0)** | **`full` SPADEDecoder (`net="onnx"`)** | `84.7 ms/f` (`11.8 fps`) | **`89.2–111.0 ms/f` (`23.6–29.6 s` wall)** | `+1.1–3.3 GB` ΔGTT | Best visual sharpness on Halo; `0 B` swap, `+0.0000 GB` post-exit leak. |
| **AMD Strix Halo (CPU)** | `onnx-cpu` | `428.6 ms/f` (`2.3 fps`) | `553.4 ms/f` (`119.3 s` render) | CPU RAM | `46.56 dB` PSNR vs ROCm. |
| **AMD Strix Halo (Chromium 150 RADV)** | Browser WebGPU (`browser/web/`) | — | `299–380 ms/f` (`93.45 s` for `246 f`) | `~172 MB` IndexedDB | Requires `sync_pkg.py` + Vulkan flags; patch head motion to `0.0` in JS/Pyodide before shipping! |

---

## 3. Copy-Paste Verified Production Install & Run Recipes

### A. RTX 5090 Workstation (Recommended Safe Locked-Head Recipe — `3.7–4.9 s`)

```bash
git clone --depth 1 https://github.com/Ampixa/talkinghead.git && cd talkinghead
uv venv --python 3.12 .venv
# Install CUDA 13.0 PyTorch into .venv, then:
uv pip install --python .venv/bin/python -e .
# Optional (only for 2.6–5.0 ms/f live realtime servers):
# uv pip install --python .venv/bin/python tensorrt

AMPIXA_TH_CACHE=./weights .venv/bin/python - << 'EOF'
from ampixa_talkinghead import Avatar

# ONLY QA-passing configuration:
# 1) Medium-framed, closed-mouth portrait (NOT a tight close-up or wide grin)
# 2) renderer="full" (68-86 fps on RTX 5090 — zero reason to use softer realtime)
# 3) network_backend="onnx" (avoids Linux audio-prep stalls)
# 4) head_motion=0.0 & emotion=None (prevents bobblehead neck shear & jaw lock)
av = Avatar("medium_closed_mouth_portrait.jpg", renderer="full", network_backend="onnx")
av.speak("clean_studio_voice.wav", "locked_full.mp4", emotion=None, head_motion=0.0, seed=1)
print(av.last_stats)
EOF
```

### B. AMD Strix Halo ROCm (41× Linux Init Fix + Locked-Head Safe Recipe)

```bash
AMPIXA_TH_CACHE=./weights .venv/bin/python - << 'EOF'
from ampixa_talkinghead import Avatar

# Use renderer="full" (24-29 s wall) for recorded sharpness, or "realtime" (12-13.5 s) for speed.
# ALWAYS pass network_backend="onnx", head_motion=0.0, emotion=None.
av = Avatar("medium_closed_mouth_portrait.jpg", renderer="full", network_backend="onnx")
av.speak("clean_studio_voice.wav", "halo_locked_full.mp4", emotion=None, head_motion=0.0, seed=1)
print(av.last_stats)
EOF
```

### C. Linux Chromium RADV Vulkan Browser WebGPU (Tech Demo — Patch Head Motion Before Shipping)

```bash
cd talkinghead
.venv/bin/python browser/scripts/sync_pkg.py --weights ./weights
python3 -m http.server 8794 --directory browser/web --bind 127.0.0.1 &

chromium \
  --enable-unsafe-webgpu \
  --enable-features=Vulkan \
  --use-angle=vulkan \
  --ignore-gpu-blocklist \
  "http://127.0.0.1:8794/test.html?face=/path/to/portrait.jpg&audio=/path/to/voice.wav&seed=1"
```

---

## 4. Hard Agent Guardrails (Non-Negotiable)

1. **NEVER omit `head_motion=0.0`:** Default `head_motion=1.0`, `0.25`, `1.5`, and `gestures=[...]` all fail visual QC with horizontal paste-back seam cliffs (`13.5–19.2`), stretched necks, and lateral blur melt (`86.4%–89.9%`).
2. **NEVER pass any `emotion` preset:** Always pass `emotion=None`. `emotion="happy"` pins the mouth half-open across silence; the other 6 moods are dead placebos.
3. **NEVER use tight close-ups, open-mouth grins, or experimental video dubbing in production:** Tight close-ups expose SPADE's waxy blur ceiling (`83.9%`); open-mouth smiles stay parted during silence; video dubbing produces dark over-gaping mouths (`80.8%`) and `0.110` lip-audio correlation.
4. **ALWAYS pass `network_backend="onnx"` on Linux ROCm:** Cuts `Avatar()` cold init from `60.42 s` to `0.67–2.11 s` (`41×`) and motion extraction from `14.94 s` to `0.30–0.66 s` (`40×`).
5. **Run deterministic post-render QA:** Validate every rendered avatar clip with `python scripts/qa-video.py <clip.mp4> --mode portrait` before shipping so `BLUR_MELT`, `NECK_SEAM_BOBBLEHEAD`, `TEMPORAL_WOBBLE`, and `SILENCE_MOUTH_OPEN` are caught mechanically.
6. **Need actual head/body acting?** Skip TalkingHead and route to a full-frame diffusion avatar such as `#011` `LongCat-Video-Avatar`.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar · Raw SKILL.md: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
