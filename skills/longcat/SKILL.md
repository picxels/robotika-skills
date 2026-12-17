---
name: longcat-video-avatar-1-6
description: Production playbook for Meituan LongCat Video Avatar 1.6 (MIT) in ComfyUI — official descriptive prompting format, verified 8-step DMD→OPSD node wiring, segment math, four empirically tested lab traps, and lossless +0.12s FFmpeg lip-sync tightening.
license: MIT
metadata:
  source: https://robotikamagazine.com/issues/2026-12-11-lab-longcat
  issue: "011"
  tested_on: "NVIDIA RTX 5090 (32 GB) · ComfyUI-LongCat-Avatar · 9-clip Vault 19 shoot + SageAttention 2.2.0"
---

# LongCat Video Avatar 1.6 — Production ComfyUI Playbook

Use this skill whenever generating audio-driven talking-portrait video locally or on RunPod with **Meituan LongCat Video Avatar 1.6** (`MIT` weights) inside `ComfyUI-LongCat-Avatar`.

---

## 1. Exact Verified Software & Weight Stack (All Ungated)

1. **Custom Nodes (`0` extra pip dependencies):**
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/PedroMarinhoDev/ComfyUI-LongCat-Avatar.git
   ```
2. **LongCat 1.6 Checkpoints (`models/longcat-video-avatar/`):**
   Download from `PedroMarinhoDev/LongCat-Video-Avatar-1.6-ComfyUI`:
   - `longcat_video_avatar_1.6_int8_convrot.safetensors` (`MIT` DiT)
   - `longcat_video_avatar_1.6_dmd_lora_bf16.safetensors` (`MIT` early-step structural LoRA)
   - `longcat_video_avatar_1.6_opsd_lora_bf16.safetensors` (`MIT` late-step facial-detail LoRA)
   - `whisper_large_v3_encoder_fp16.safetensors` (`Apache-2.0` audio encoder)
3. **Shared Wan 2.1 Text Encoder & VAE (`models/text_encoders/` & `models/vae/`):**
   Download from `Comfy-Org/Wan_2.1_ComfyUI_repackaged`:
   - `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (`Apache-2.0`, loaded via `CLIPLoader` with `type="wan"`)
   - `wan_2.1_vae.safetensors` (`Apache-2.0`)
4. **Recommended Launch Flags (32 GB RTX 5090 / 48 GB L40S / 80 GB H100):**
   ```bash
   python main.py --listen 127.0.0.1 --port 8188 --use-sage-attention
   # (Or --use-ck-attention if SageAttention 2.2.0 is not installed)
   ```
   - **Harmless log warning:** With `--use-sage-attention`, expect ~32 lines of `Error running sage attention: Input tensors must be in dtype of torch.float16 or torch.bfloat16, using pytorch attention instead`. Do **not** abort — LongCat keeps a subset of audio/conditioning ops in `float32`; ComfyUI safely falls back only on those ops while delivering the full **38% speedup** (`115.4s → 71.7s` for 6.30s at `768×512`).

---

## 2. Official Meituan Prompting Rules (Critical)

LongCat 1.6 was trained on **rich 2–3 sentence present-continuous descriptive narratives**, NOT comma-separated Stable Diffusion tag lists. Short tags yield stiff, wooden facial animation.

### Four-Part Prompt Blueprint
1. **Shot & Subject:** Camera lens, framing, exact subject appearance & wardrobe matching `start_image`.
2. **Explicit Verbal-Action Cue:** Always describe the subject actively speaking (`"Looking directly into the lens, she is speaking calmly and decisively with crisp natural lip movements..."`).
3. **Secondary Micro-Motion:** Specify realistic blinks, subtle brow shifts, breathing, slight head nods, or wind moving hair.
4. **Lighting & Locked Environment:** Describe background illumination and explicitly anchor steady set elements (`"while the riveted steel bulkhead stays locked and steady"`).

### Verified Production Example (Shot 05 — 85 mm Close-Up)
> *"An intimate 85mm cinematic close-up of a poised retro-futuristic woman with pale skin, piercing green eyes, crimson lips, sculpted dark 1950s hair, and exposed brushed-gunmetal cybernetic throat joints inside a dimly lit underground Vault radio deck. Gazing intensely into the lens, she is speaking decisively and crisply with sharp, precise lip articulation on every syllable, composed micro-expressions, subtle chin movements, and steady breathing. Soft warm amber Nixie tubes and a glowing green oscilloscope waveform blur into rich shallow-depth bokeh behind her while the riveted steel bulkhead stays locked and steady."*

---

## 3. Verified ComfyUI Graph & Node Parameters

Wire these exact nodes for API or UI execution:
- `LongCatAvatarModelLoader` → `unet_name: "longcat-video-avatar/longcat_video_avatar_1.6_int8_convrot.safetensors"`
- `CLIPLoader` → `clip_name: "umt5_xxl_fp8_e4m3fn_scaled.safetensors"`, `type: "wan"`
- `CLIPTextEncode` → Official 2–3 sentence descriptive prompt
- `VAELoader` → `vae_name: "wan_2.1_vae.safetensors"`
- `LoadImage` → Clean solo-speaker portrait cropped to target bucket
- `LoadAudio` → Clean, dry, peak-limited (`<= 0.88`) mono/stereo WAV or MP3
- `AudioEncoderLoader` → `audio_encoder_name: "whisper_large_v3_encoder_fp16.safetensors"`
- `LongCatAvatarAudioEncode` → `(audio_encoder, audio)`
- `LongCatAvatarVideo`:
  - `dmd_lora`: `"longcat-video-avatar/longcat_video_avatar_1.6_dmd_lora_bf16.safetensors"`
  - `opsd_lora`: `"longcat-video-avatar/longcat_video_avatar_1.6_opsd_lora_bf16.safetensors"`
  - `sampler_name`: `"euler"`
  - **`mix_steps`: `4`**, **`mix_alpha`: `1.0`** *(Official 1.6 default: first 4 steps DMD for structural stability, last 4 steps OPSD for facial detail. Lab-verified `6.64` mean / `9.23` peak RGB MAE improvement over `mix_steps=0` on identical seed.)*
  - **`ref_img_index`: `10`** *(Anchors facial identity across multi-segment continuations — verified zero drift across `18.95s` / `473` frames / `6` segments.)*
  - `max_segments`: `0` *(Auto-calculates segments from audio duration)*
  - `encoder`: `"h264 nvenc"`
- `SaveVideo` → `format: "mp4"`, `codec: "auto"`

### Approved 480p Resolution Buckets & Segment Math
- **Landscape `3:2`:** `768×512` (recommended studio/cinema default)
- **Vertical `2:3` / mobile:** `576×864`, `576×720`, or `704×1056`
- **Avoid `1280×720` on 32 GB GPUs:** Host RAM spikes past `25 GiB` and step time slows dramatically.
- **Exact segment formula (25 fps):** Segment 1 = `93` frames (`3.72s`). Every continuation reuses `13` overlap frames and adds `+80` net frames (`+3.20s`).
  $$\text{segments} = 1 + \left\lceil \frac{\max(0,\ \lfloor \text{duration\_s} \times 25 \rfloor - 93)}{80} \right\rceil$$

---

## 4. Four Empirically Proven Lab Traps (Do Not Repeat)

| Trap | What Happens in Practice | Mandatory Fix |
| --- | --- | --- |
| **1. Multiple Faces / Animals in Frame** | Single-speaker `LongCatAvatarVideo` applies Whisper audio cross-attention across the full spatial grid — a second person (or even a foreground horse!) will open its mouth in sync with the dialogue. | Frame **strictly ONE solo speaker** per shot; build multi-character conversations via clean film editing & cutaways. |
| **2. Omitting `start_image` in Distilled `AT2V`** | Distilled 8-step CFG `1.0` mode has no negative prompt. Omitting `start_image` collapses realism into an oversaturated plastic aesthetic, invents garbled background text (`93PM513 6-`), and can trigger fake Chinese subtitle overlays. | Always pass a high-craft `start_image` keyframe (or switch to 50-step Dual-CFG Base mode with negative prompt `"subtitles, caption"`). |
| **3. Feeding Music / Static Under Vocals** | `ComfyUI-LongCat-Avatar` skips MDX vocal separation. Mixing 1950s static + synth bed under speech on identical seed shifted frames by `3.90` MAE and damped `p95` mouth motion by **`-12.4%`**. | Pre-clean dry speech with `ffmpeg` (`silenceremove` + `alimiter=limit=0.88`). Mix wind, room tone, and music only in post-production. |
| **4. Uncorrected 3-Frame (`+0.12s`) Lip Lead** | Cross-correlation of mouth-ROI motion vs. 25 fps audio RMS peaks consistently at **`+3 frames` (`+0.12s`)** early mouth opening. | Always run the post-process lip-sync shift below. |

---

## 5. Audio Prep & Lossless `+0.12s` Post-Production Commands

### Pre-Clean Dry Speech Input (Before ComfyUI)
```bash
ffmpeg -y -i raw_voice.wav \
  -af "areverse,silenceremove=start_periods=1:start_silence=0.08:start_threshold=-40dB,areverse,silenceremove=start_periods=1:start_silence=0.04:start_threshold=-40dB,apad=pad_dur=0.18,alimiter=limit=0.88" \
  -ar 24000 -ac 1 dry_clean.wav
```

### Tighten Lip Sync on a Standalone Clip (Lossless, `< 0.2s` on CPU)
```bash
ffmpeg -y -i longcat_raw.mp4 -itsoffset 0.12 -i longcat_raw.mp4 \
  -map 1:v:0 -map 0:a:0 -c copy -shortest -movflags +faststart longcat_synced.mp4
```

### Tighten Lip Sync for Multi-Shot Short-Film Concatenation (Zero Truncation)
> **Warning:** Never combine FFmpeg single-pass `loudnorm` with `amix=duration=first` and `-shortest` — `loudnorm` buffers ~3 seconds internally and will clip the final ~2.9 seconds of every line. Use zero-latency `volume` + `alimiter` plus `tpad` so every clip begins cleanly at `0.000s` PTS:
```bash
ffmpeg -y -i longcat_raw.mp4 \
  -vf "tpad=start_duration=0.12:start_mode=clone,format=yuv420p" \
  -af "aresample=44100,highpass=f=70,volume=1.15,alimiter=limit=0.92" \
  -c:v libx264 -preset medium -crf 18 -c:a aac -b:a 192k \
  -movflags +faststart longcat_timeline_ready.mp4
```

---

## 6. Verified RTX 5090 (32 GB) Timing Benchmarks

| Shot / Preset | Bucket | Duration (`25 fps`) | Wall Time | Peak VRAM |
| --- | --- | ---: | ---: | ---: |
| 2-segment dialogue (`SageAttention`) | `768×512` | `6.30s` (`157f`) | `71.7s` | `31,168 MiB` |
| 2-segment finale (`--use-ck-attention`) | `768×512` | `6.73s` (`168f`) | `75.7s` | `31,837 MiB` |
| 3-segment daylight (`--use-ck-attention`) | `768×512` | `10.02s` (`250f`) | `111.2s` | `31,841 MiB` |
| 4-segment 85 mm (`mix_steps=4`) | `768×512` | `11.27s` (`281f`) | `146.4s` | `31,865 MiB` |
| 3-segment mobile vertical | `576×864` | `9.08s` (`226f`) | `149.1s` | `31,846 MiB` |
| 6-segment long monologue (`ref_img_index=10`) | `768×512` | `18.95s` (`473f`) | `224.5s` | `31,841 MiB` |
