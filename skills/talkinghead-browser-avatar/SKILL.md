---
name: talkinghead-rocm-webgpu
description: Dual-bench playbook for Ampixa TalkingHead (ampixa-talkinghead Apache-2.0, 173-248 MB) across RTX 5090 (TensorRT 2.6 ms/f, CUDA 4.9 ms/f, Full SPADE 11.6 ms/f, 4.7 s video dubbing), AMD Strix Halo ROCm (30.9-40.8 ms/f), and Linux Chromium WebGPU, including the 8-emotion audit, 7 scripted gestures, and network_backend="onnx" 41x fix.
---

# Ampixa TalkingHead (`ampixa-talkinghead` · `Apache-2.0`) — Dual-Bench Playbook (RTX 5090 & AMD Strix Halo)

Use this skill whenever an agent or developer needs **ultra-fast single-photo lip sync or moving-video re-dubbing** (`172.9 MB` `realtime` / `248 MB` `full`, **`Apache-2.0`**) across **NVIDIA RTX 5090 (`CUDA 13.0` + `TensorRT 11.5`)**, **AMD Strix Halo (`ROCm 10.0`)**, **CPU (`onnxruntime`)**, or **zero-install browser WebGPU (`Chromium` + `RADV Vulkan`)**.

**Honest Motion Scope (`8.1 / 10`):** From a **still photo**, TalkingHead warps ONLY the `512×512` head crop (shoulders stay 100% frozen). To get full breathing shoulders and dramatic upper-body acting at TalkingHead speed, use the **hybrid dubbing chain**: generate one reusable moving clip in `#011` LongCat 14B and re-dub unlimited new voice lines onto it via `Avatar("clip.mp4").speak("new.wav")` (`4.70 s` on RTX 5090 in full `SPADEDecoder` quality).

## 1. Dual-Bench Speed & Hardware Matrix (Vera-9 `246f` / `9.84 s` & Cover `270f` / `10.8 s`)

| Hardware & Backend | `device_report()` | `init_s` (`net=onnx`) | Warm `speak()` Render (`ms/f`) | Total Warm Wall | Peak Memory | Parity & Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **RTX 5090 · TensorRT `11.5.0.63` (`realtime`)** | **`2.6 ms/f`** (`385 fps`) | `0.46–0.91 s` | **`1.28 s` (`5.0 ms/f`)** | **`1.63 s`** (`9.84 s` clip!) | `76 MB` PyTorch + TRT engine | `46.61 s` 1-time engine compile; **`45.11 dB` PSNR vs CUDA**. |
| **RTX 5090 · PyTorch CUDA `13.0` (`realtime`)** | **`4.9 ms/f`** (`204 fps`) | `0.46–3.60 s` | **`1.76 s` (`6.9 ms/f`)** / `2.62 s` (`9.1 ms/f`) | **`2.11–3.24 s`** | `1.17–1.67 GB` VRAM | Zero compile wait; `6.3×` faster than Halo ROCm. |
| **RTX 5090 · PyTorch CUDA `13.0` (`full SPADE`)** | **`11.6 ms/f`** (`86 fps`) | `0.49 s` | **`3.35 s` (`13.3 ms/f`)** / `4.08 s` (`14.6 ms/f`) | **`3.68–4.88 s`** | `2.26–2.77 GB` VRAM | **Best default on RTX 5090:** full sharpness at `>68 fps`! |
| **RTX 5090 · Experimental Video Dubbing (`full`)** | — | `45.75 s` *(18 s video)* | **`4.70 s` (`16.8 ms/f`)** (`270f`) | **`5.82 s`** | `2.79 GB` VRAM | Keeps full moving shoulders/acting from LongCat 14B! |
| **AMD Strix Halo · ROCm `10.0` (`realtime`, `net=onnx`)** | **`30.9 ms/f`** (`32 fps`) | `0.80–2.11 s` | **`10.16–10.28 s` (`37.7–40.8 ms/f`)** | **`12.29–13.49 s`** | `+1.75 GB` ΔGTT | True real-time `25 fps` on integrated graphics. |
| **AMD Strix Halo · ROCm `10.0` (`full SPADE`, `net=onnx`)** | `84.7 ms/f` | `0.75–1.18 s` | `24.25–27.43 s` (`89.2–111.0 ms/f`) | `26.74–29.55 s` | `+1.68 GB` ΔGTT | Best recorded sharpness on Halo (`37.0–38.9 dB` vs `rt`). |
| **Threadripper 9970X / Halo CPU (`onnx-cpu`)** | `158.0` / `428.6 ms/f` | `4.72 s` | `119.28 s` (`553.4 ms/f` Halo) | `119.49 s` | `4.42 GB` RSS | `46.56 dB` PSNR match; `14.0×` slower than Halo ROCm. |
| **Linux Chromium `150` RADV WebGPU (`browser/web/`)** | — | `5.4–9.2 s` | `64.3–93.5 s` (`299.2–379.9 ms/f`) | `65.5–95.4 s` | Browser WebGPU | Zero Python install; exports H.264 + AAC MP4 in-tab. |

## 2. Seven Bench-Verified Guardrails & Feature Findings

1. **8-Emotion Audit (First Full Visual Verification):** Across all 8 emotion labels (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`, `contempt` vs `None`), **`emotion="happy"` breaks resting lip closure** (jams mouth half-open in silence at `00:00` and `00:10`), while `angry`, `sad`, `surprise`, `fear`, `disgust`, and `contempt` show **virtually zero eyebrow/acting difference from `neutral`**! **Always leave `emotion=None`.**
2. **Scripted 7-Gesture Choreography Works Reliably:** Passing explicit timestamped gesture dicts (`nod`, `double_nod`, `shake`, `tilt`, `look_left`, `look_right`, `look_up`) fires cleanly on cue (`8.3 ms/f` on RTX 5090), and `head_motion` scales sway cleanly from `0.0` (locked) to `1.5` (lively).
3. **Experimental Video Dubbing (`Avatar("video.mp4").speak("new.wav")`) Solves Frozen Shoulders:** Passing a moving clip (e.g., `#011` LongCat 14B) takes ~`2.5 s/sec-of-video` once to register (`45.75 s` for an 18 s clip), then re-dubs new audio in **`4.70 s`** (`16.8 ms/f` full `SPADEDecoder` on RTX 5090) while keeping 100% of the source video's breathing shoulders and body acting.
4. **Always Pass `network_backend="onnx"` on Linux:** Default `network_backend="auto"` wastes `60.42 s` init + `14.94 s` CPU motion on Halo ROCm (and `6.14 s` init + `4.95 s` cold motion on RTX 5090). `network_backend="onnx"` drops init to `0.46–2.11 s` and warm motion to `0.06–0.44 s`.
5. **On RTX 5090, Skip `realtime` for Recorded Video — Use `renderer="full"`:** `full` `SPADEDecoder` runs at **`13.3–14.6 ms/f` (`68–75 fps` — nearly `3×` faster than real time!)** in `2.3–2.8 GB` VRAM while keeping maximum eyelashes, lipstick, and teeth sharpness. Reserve TensorRT `realtime` (`2.6–5.0 ms/f`) for ultra-low-latency streaming servers.
6. **Closed-Mouth Portraits Only (`lip_gap < 0.12 * mouth_width`):** Open-mouth smiles warn and remain parted during silent pauses.
7. **Browser WebGPU Requires `sync_pkg.py` + Linux Vulkan Flags:** Run `python browser/scripts/sync_pkg.py --weights <dir>` (avoids `py/pkg/manifest.json: HTTP 404`) and pass `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist`.

## 3. Verified Python Recipes (RTX 5090 CUDA/TensorRT & AMD Halo ROCm)

```bash
git clone --depth 1 https://github.com/Ampixa/talkinghead.git && cd talkinghead
uv venv --python 3.12 .venv
# Install CUDA 13.0 or ROCm 10.0 PyTorch into .venv, then:
uv pip install --python .venv/bin/python -e .
# Optional on NVIDIA for 2.6-5.0 ms/f realtime TensorRT (46.6 s one-time compile):
uv pip install --python .venv/bin/python tensorrt
```

```python
import os
from ampixa_talkinghead import Avatar

os.environ["AMPIXA_TH_CACHE"] = os.path.expanduser("./weights")

# 1) Best quality single-photo render (full SPADEDecoder: 14.6 ms/f on RTX 5090, 90.9 ms/f on Halo)
av = Avatar("closed_mouth_portrait.jpg", renderer="full", network_backend="onnx")
av.speak(
    "studio_voice.wav",
    "out_choreo.mp4",
    emotion=None,       # CRITICAL: emotion="happy" jams mouth open; other 6 emotions barely differ
    head_motion=0.6,
    gestures=[
        {"t": 0.8, "type": "nod", "dur": 0.8, "amp": 10},
        {"t": 3.5, "type": "shake", "dur": 1.1, "amp": 12},
        {"t": 6.4, "type": "look_left", "dur": 1.0, "amp": 14},
        {"t": 9.1, "type": "look_up", "dur": 0.9, "amp": 10},
    ],
    seed=1,
)

# 2) Hybrid cinema dubbing (keep breathing shoulders from a LongCat/video clip, re-dub lips in 4.7 s!)
dub = Avatar("moving_actor_clip.mp4", renderer="full", network_backend="onnx")
dub.speak("new_dialogue.wav", "dubbed_full.mp4", emotion=None, head_motion=0.0, seed=1)
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar · Raw SKILL.md: https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
