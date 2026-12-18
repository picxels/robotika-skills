---
name: talkinghead-rocm-webgpu
description: Run Ampixa TalkingHead (ampixa-talkinghead Apache-2.0) 172.9-248 MB single-photo talking avatars on AMD Strix Halo ROCm (30.9-40.8 ms/frame) and Linux Chromium RADV WebGPU, including the network_backend="onnx" 40x audio-motion fix, the emotion="happy" stuck-open mouth bug, and closed-mouth portrait rules.
---

# Ampixa TalkingHead (`ampixa-talkinghead` · `Apache-2.0`) — ROCm & WebGPU Skill

Use this skill whenever an agent or developer needs **lightweight single-photo + speech lip-synced MP4 talking avatars** (`172.9 MB` `realtime` / `248 MB` `full`, **`Apache-2.0`**) on **AMD Strix Halo (`PyTorch 2.13+rocm10.0` / `gfx1151`)**, **Linux CPU (`onnxruntime`)**, or **zero-install browser WebGPU (`Chromium` + `RADV Vulkan`)**.

**Honest Motion Scope (7.8/10):** TalkingHead warps ONLY the `512×512` head crop and keeps shoulders, torso, and clothing 100% locked. Use it for fast lightweight talking heads and browser demos — route dramatic upper-body/shoulder acting to heavy video diffusion (`#011` LongCat-Video-Avatar 14B).

## 1. Decision Matrix (Bench-Verified on AMD Strix Halo)

| Mode | Backend | Render Speed | Full `speak()` Wall (`net=onnx`) | Motion & Quality Audit |
| :--- | :--- | :---: | :---: | :--- |
| **`renderer="realtime", network_backend="onnx"`** | ONNX CPU (`HuBERT`/`LMDM`) + ROCm FP16 render | **`37.7–46.4 ms/f`** (`30.9 ms/f` synthetic) | **`12.29 s`** (`10.8 s` vocal-studio clip, `1.34 s` init, `0.44 s` motion) · **`13.49 s`** (`9.84 s` Vera-9) | True real-time `~25 fps`; shoulders stay locked; slightly softer eyelashes/teeth (`37.0–38.9 dB` vs `full`). |
| **`renderer="full", network_backend="onnx"`** | ONNX CPU (`HuBERT`/`LMDM`) + ROCm FP16 `SPADEDecoder` | **`89.2–111.0 ms/f`** (`84.7 ms/f` synthetic) | **`26.74–29.55 s`** (`0.75–1.18 s` init, `0.34–0.66 s` motion) | **Crispest lip contour, eyelashes, skin pores & teeth** — best default for recorded MP4 exports. |
| **`renderer="realtime", network_backend="auto"`** *(trap)* | PyTorch CPU motion + ROCm FP16 render | `39.5 ms/f` warm | `60.42 s` init + `14.94–21.32 s` motion (`23.71–35.09 s` wall) | Wastes ~75 s cold on Linux ROCm; always override with `network_backend="onnx"`. |
| **`renderer="onnx-cpu"`** | `onnxruntime 1.32.0` CPU | `553.4 ms/f` (`428.6 ms/f` synthetic) | `119.49 s` (`215f`, `4.42 GB` RSS) | `46.56 dB` PSNR match to ROCm `realtime`, `14.0×` slower render loop. |
| **Browser WebGPU** (`browser/web/`) | `onnxruntime-web 1.31.1` + Pyodide `0.29` (RADV Vulkan) | **`299.2–379.9 ms/f`** | `9.2 s` init, `0.54 s` reg, `1.90 s` motion, `93.45 s` render (`246f` Vera-9, `1.30 MB` MP4) | **Zero Python install**; `1.46×–1.85×` faster than native `onnx-cpu`, exports H.264 + AAC MP4 in-tab. |

## 2. Six Mandatory Bench-Verified Guardrails

1. **Leave `emotion=None` (NEVER Blindly Set `emotion="happy"`):** Motion video inspection proved `emotion="happy"` forces the mouth permanently open into a frozen half-grin from `00:00` through trailing silence at `00:10`, even on a closed-mouth portrait. Leaving `emotion=None` restores clean lip closure at rest and pauses.
2. **Always Supply a Closed-Mouth Portrait (`lip_gap < 0.12 * mouth_width`):** Open-mouth smiling source photos trigger `The mouth may not fully close; use a closed-mouth photo.` and keep teeth parted during every silent pause. Closed-mouth frontal AND 3/4 android portraits (including exposed chrome necks) track cleanly without smearing metal hardware.
3. **Pass `network_backend="onnx"` on Linux ROCm:** Default `network_backend="auto"` only picks ONNX on macOS Apple Silicon or qualified Windows DirectML, causing `60.42 s` init and `14.94–21.32 s` CPU audio/motion prep on Linux ROCm. Setting `network_backend="onnx"` drops init to **`0.75–2.11 s`** (`41×` faster) and motion prep to **`0.30–0.66 s`** (`40×` faster).
4. **Pick `renderer="full"` for Recorded Exports:** `full` (`SPADEDecoder`, `~90 ms/f`, `26.7 s` total on a `10.8 s` clip with `net=onnx`) delivers noticeably sharper eyelashes, lipstick lines, and teeth than `realtime`.
5. **Know `idle()` / `blink()` Limits:** `av.idle(duration=6.0)` renders quickly (`36.6–43.1 ms/f`, `0.0 s` motion prep) and loops cleanly to frame 0, but motion is very subtle (almost still micro-sway). Treat it as a gentle anti-freeze background loop, not expressive acting.
6. **Browser WebGPU Prerequisites on Linux:** Run `python browser/scripts/sync_pkg.py --weights <weights_dir>` before serving `browser/web/` (fixes `py/pkg/manifest.json: HTTP 404`) and launch Linux Chromium with `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist`.

## 3. Verified Minimal Python Setup (AMD Halo ROCm)

```bash
git clone --depth 1 https://github.com/Ampixa/talkinghead.git
cd talkinghead
uv venv --python 3.14 .venv
# Install ROCm/CUDA PyTorch into .venv first, then:
uv pip install --python .venv/bin/python -e .
```

```python
import os
from ampixa_talkinghead import Avatar

os.environ["AMPIXA_TH_CACHE"] = os.path.expanduser("./weights")

# Keep emotion=None so lips close cleanly during silence!
av = Avatar("closed_mouth_portrait.jpg", renderer="full", network_backend="onnx")
av.speak("speech.wav", "speak_full.mp4", emotion=None, head_motion=1.1, gestures="auto", seed=1)

# Switch to renderer="realtime" when <40 ms/frame live throughput beats crisp close-up detail:
av_rt = Avatar("closed_mouth_portrait.jpg", renderer="realtime", network_backend="onnx")
av_rt.speak("speech.wav", "speak_realtime.mp4", emotion=None, head_motion=1.0, gestures="auto", seed=1)
```

## 4. Verified Browser WebGPU Build (Linux Chromium RADV)

```bash
cd talkinghead
.venv/bin/python browser/scripts/sync_pkg.py --weights ./weights
python3 -m http.server 8794 --directory browser/web --bind 127.0.0.1 &
chromium --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist \
  "http://127.0.0.1:8794/test.html?face=examples/portrait.jpg&audio=examples/speech.wav&seed=1"
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar · Raw SKILL.md: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
