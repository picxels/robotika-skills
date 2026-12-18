---
name: talkinghead-rocm-webgpu
description: Run Ampixa TalkingHead (ampixa-talkinghead Apache-2.0) real-time 172.9 MB lip-synced avatar generation on AMD Strix Halo ROCm (39.5 ms/frame) and Linux Chromium RADV WebGPU (299.2 ms/frame), including the network_backend="onnx" 40x audio-motion speedup and closed-mouth portrait rules.
---

# Ampixa TalkingHead (`ampixa-talkinghead` · `Apache-2.0`) — ROCm & WebGPU Skill

Use this skill whenever an agent or developer needs **lightweight single-photo + audio lip-synced MP4 talking avatars** (`172.9 MB`–`248 MB` weights, **`Apache-2.0`**) on **AMD Strix Halo (`PyTorch 2.13+rocm10.0` / `gfx1151`)**, **Linux CPU (`onnxruntime`)**, or **zero-install browser WebGPU (`Chromium` + `RADV Vulkan`)**.

## 1. Decision Matrix (Bench-Verified on AMD Strix Halo)

| Mode | Backend | Render Loop (`device_report`) | Warm `speak()` (`215f` / `8.6 s`) | Quality & Visual Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **`renderer="realtime"`** *(default)* | PyTorch ROCm FP16 (`torch-cuda`) | **`30.9 ms/f`** | `39.5 ms/f` (`8.70 s` render + `14.94 s` CPU audio/motion = `23.71 s`) | Real-time `>25 fps`; slightly softer skin pores & teeth (`30.07 dB` vs `full`). |
| **`renderer="realtime", network_backend="onnx"`** | ONNX CPU (`HuBERT`/`LMDM`) + ROCm FP16 render | `30.9 ms/f` | **`0.37 s` audio/motion (`40.4×` faster!)**, `1.45 s` init (`41.7×` faster!) | **Fastest cold/single-clip path (`16.45 s` warm, `23.85 s` cold)**; watch CPU thread contention on render (`72.9 ms/f`). |
| **`renderer="full"`** | PyTorch ROCm FP16 (`SPADEDecoder`) | `84.7 ms/f` | `90.9 ms/f` (`19.76 s` render, `35.06 s` wall) | **Sharpest skin pores, freckles, stubble & teeth** — use for final non-realtime exports. |
| **`renderer="onnx-cpu"`** | `onnxruntime 1.32.0` CPU | `428.6 ms/f` | `553.4 ms/f` (`119.28 s` render, `0.13 s` warm audio/motion) | `46.56 dB` PSNR match to ROCm `realtime`, `14.0×` slower render loop. |
| **Browser WebGPU** (`browser/web/`) | `onnxruntime-web 1.31.1` + Pyodide `0.29` (RADV Vulkan) | — | **`299.2 ms/f`** (`64.32 s` render + `1.18 s` motion, `5.4 s` init) | **Zero Python install**; `1.85×` faster than native `onnx-cpu`, exports `6.67 MB` H.264 MP4 in-tab. |

## 2. Five Mandatory Bench-Verified Guardrails

1. **Always Supply a Closed-Mouth Portrait (`lip_gap < 0.12 * mouth_width`):** Open-mouth smiles trigger `The mouth may not fully close; use a closed-mouth photo.` and stay visibly parted with exposed teeth during every silent pause (`talkinghead-kiri-openmouth-fail.mp4`). Closed-mouth frontal AND 3/4 portraits (including exposed chrome android necks) track cleanly with zero smearing.
2. **Fix the `60.4 s` Init + `21.3 s` Audio/Motion Bottleneck on Linux ROCm:** Because `Avatar._select_network_backend("auto", "realtime")` only selects `"onnx"` on macOS Apple Silicon or qualified Windows DirectML, Linux ROCm defaults to PyTorch CPU for `HuBERT` + `LMDM` (`60.42 s` init, `21.32 s` cold / `14.94 s` warm audio+motion). Pass `network_backend="onnx"` (or `AMPIXA_TH_NETWORK_BACKEND=onnx`) to drop init to **`1.45 s`** and audio/motion prep to **`0.37–0.76 s`** (`40.4×` warm speedup).
3. **Browser WebGPU Requires `sync_pkg.py` + Linux Chromium Vulkan Flags:** Serving `browser/web/` straight from `git clone` fails with `Error: could not download py/pkg/manifest.json: HTTP 404`. Run `python browser/scripts/sync_pkg.py --weights <weights_dir>` first, link `ampixa_talkinghead/web/examples` to `browser/web/examples`, and launch Linux Chromium with `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist`.
4. **Pick `renderer="full"` When Close-Up Detail Matters:** `realtime` uses a 2× channel-pruned decoder (`39.5 ms/f`) that slightly smooths freckles, whiskers, and teeth (`30.07 dB` PSNR vs `full` on `face15.jpg`). Switch to `renderer="full"` (`90.9 ms/f`) whenever frame-by-frame crispness beats live throughput.
5. **Pre-Generate Silent `blink()` / `idle()` Loops Once Per Avatar:** `avatar.blink(dur=4.0)` (`39.8 ms/f`) and `avatar.idle(dur=6.0)` (`39.1 ms/f`) skip HuBERT/LMDM (`audio_motion_s = 0.0`) and snap back to frame 0 pose for seamless `<video autoplay muted loop playsinline>` chat idle states.

## 3. Verified Minimal Python Setup (AMD Halo ROCm)

```bash
git clone --depth 1 https://github.com/Ampixa/talkinghead.git
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -e ./talkinghead
# Ensure ROCm PyTorch (e.g. torch==2.13.0+rocm10.0.0) is in the same venv
export AMPIXA_TH_CACHE="$PWD/weights"
```

```python
from ampixa_talkinghead import Avatar

# Fast ROCm realtime + fast ONNX audio/motion prep:
av = Avatar("closed_mouth_portrait.jpg", renderer="realtime", network_backend="onnx")
av.idle("idle.mp4", duration=4.0, seed=1)
av.speak("speech.wav", "talk_realtime.mp4", emotion="happy", head_motion=1.1, gestures="auto", seed=1)

# High-detail SPADEDecoder pass (sharper skin/teeth, ~91 ms/frame on Halo):
av_hq = Avatar("closed_mouth_portrait.jpg", renderer="full")
av_hq.speak("speech.wav", "talk_full.mp4", seed=1)
```

## 4. Verified Browser WebGPU Build (Linux Chromium RADV)

```bash
cd talkinghead
python browser/scripts/sync_pkg.py --weights "$AMPIXA_TH_CACHE"
ln -sfn ../../ampixa_talkinghead/web/examples browser/web/examples
python3 -m http.server 8793 --directory browser/web --bind 127.0.0.1 &
chromium --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist \
  "http://127.0.0.1:8793/test.html?face=examples/face15.jpg&audio=examples/english_female_2.wav&seed=1"
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar · Raw SKILL.md: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
