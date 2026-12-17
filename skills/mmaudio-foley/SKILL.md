---
name: mmaudio-foley-rocm-bench
description: Run synchronized Video-to-Audio foley generation locally with MMAudio (44.1 kHz) or HunyuanVideo-Foley XL (48 kHz) on AMD Strix Halo ROCm 10.0 / CUDA, avoiding NumPy/transformers-5.x crashes, the 28x MIOpen DAC stall, zero-prompt stock music, moving-lip Simlish traps, and CC BY-NC commercial license violations.
---

# SKILL: Synchronized Video-to-Audio Foley on AMD Strix Halo (MMAudio vs. HunyuanVideo-Foley XL)

> **Verified Hardware:** AMD Ryzen AI MAX+ 395 Strix Halo (`Radeon 8060S gfx1151`, `128 GB` LPDDR5-8000 UMA, `ROCm 10.0`, `PyTorch 2.13.0+rocm10.0`, Python `3.14`). Byte-exact `+0.0000 GB` post-exit GTT leak (`63.168 GB` co-resident LLM untouched), `0 kB` swap across `21` controlled runs.

## 1. Engine Selection & Commercial Legal Firewall (READ FIRST!)

1. **R&D / Temp-Tracks / Rapid Prototyping → USE `MMAudio large_44k_v2` (`25` steps, `cfg=4.5`):**
   - Speed on AMD Strix Halo: `small_44k` = `6.65 s` warm (`1.12× RT`, `+5.20 GB`), `medium_44k` = `7.68 s` (`0.97× RT`, `+7.73 GB`), **`large_44k_v2`** = `7.07 s` (`12` steps, `1.06× RT`), **`8.36 s` (`25` steps, `0.90× RT`, `+10.31 GB`, sweet spot)**, `10.88 s` (`50` steps, `0.69× RT`).
   - Quality: **4/4** non-talking cinema scenes passed by ear (machinery hum→clunk→servo, Grand Prix V12, 1.5 s fire ignition WHOOSH, Amalfi surf `AV=0.50`).
   - **🔴 LICENSE GATE:** Code is `MIT`, **pretrained weights are `CC BY-NC 4.0` (Non-Commercial)** — NEVER ship raw MMAudio outputs in paying commercial client masters without licensing!
2. **Worldwide Commercial Client Delivery → REPLACE TEMP-TRACKS WITH LICENSED REAL SFX LIBRARIES (`CC0` / Boom / Epidemic) IN FFMPEG/DAW:**
   - **HunyuanVideo-Foley XL** (`Tencent Hunyuan Community License`: North America `<100M` MAU commercial OK, **excludes EU/UK/South Korea**) ran `8×–11×` slower (`69.2–112.0 s`, `0.05–0.11× RT`, `+13.2–14.0 GB` ΔGTT) and collapsed on `3/4` non-talking scenes (`-70.1 dBFS` silent C1@50s, `258 Hz` Grand Prix buzz, `156 Hz` Fire thump, wooden door slam on Amalfi Coast; only `C1@25s` produced crisp `14.65 kHz` latch clicks).
   - **ThinkSound / LiveFoley** are Non-Commercial; **AMD FoleyWorld** links to a private internal repo wrapping Hunyuan components.

## 2. Hard Production Guardrails (Zero Exceptions)

1. **NEVER Pass an Empty Prompt (`""`) on Clean 3D / CGI Studio Footage:**
   - Both MMAudio (upbeat corporate house beat) and HunyuanXL (piano chimes + crowd chatter) immediately hallucinate YouTube promo BGM on turntable/atelier clips.
   - ALWAYS supply concrete physical materials + `negative_prompt="music, background music, synthesizer, soundtrack, melody, human speech, talking, voice, singing"`.
2. **NEVER Feed Shots With Visible Moving Human Lips to ANY V2A Foley Model:**
   - `25 fps` Synchformer lip motion completely overrides text negative prompts (`61.5%–89.9%` energy jammed into `300–3,400 Hz` voice band + clipped Simlish gibberish on BOTH engines!).
   - For dialogue shots, bypass V2A entirely and layer clean room tone via text-only beds or real SFX stems in FFmpeg/DAW.
3. **ALWAYS Audition by Ear + Spectrogram:**
   - Peak dBFS and RMS cannot distinguish a `112 s` wooden door slam from Mediterranean surf. Inspect `0–20 kHz` STFT rolloff and listen before accepting any take.
4. **Apply Safe Peak Limiting (`-1.5 dBFS`) Without Single-Pass `loudnorm` + `-shortest`:**
   - Dynamic MMAudio ignitions can touch `0.0 dBFS` (`1` sample clip). Use `ffmpeg -af "pan=stereo|c0=c0|c1=c0,alimiter=limit=0.85:level=disabled"`.

## 3. Exact ROCm 10.0 / Python 3.14 Compatibility Fixes

- **MMAudio Numba/NumPy 2.5 Crash:** Pin **`numpy==2.4.6`** (`<2.5`) inside an isolated venv via `uv pip install --no-deps` so ROCm PyTorch stays untouched.
- **HunyuanVideo-Foley XL (5 Mandatory Patches on Linux ROCm 10.0 + `transformers 5.27+`):**
  1. **28× MIOpen DAC-VAE Stall Fix:** Wrap `dac_model.decode(latents)` with `torch.backends.cudnn.enabled = False` (cuts 5.0 s `48 kHz` decode from `~60 s` with `GemmFwdRest workspace=0` warnings down to **`2.10 s`** on native GPU ATen!).
  2. **CLAP `use_kernels` Crash:** Monkey-patch `PreTrainedModel.from_pretrained` to default `use_kernels=False`.
  3. **Removed AST Pruning Helpers:** Stub `transformers.pytorch_utils.find_pruneable_heads_and_indices` and `prune_linear_layer` before importing `hunyuanvideo_foley`.
  4. **SigLIP-2 Return Type Break:** Unwrap `out.pooler_output` when `siglip2_model.get_image_features()` returns `BaseModelOutputWithPooling`.
  5. **Broken Upstream `set_attn_mode("torch")`:** Never call `.set_attn_mode("torch")` (`hifi_foley.py:592` crashes on `SingleStreamBlock`); `hunyuanvideo-foley-xl.yaml` already configures `attn_mode: "torch"` natively.
  6. **Transitive `descript-audiotools` Deps (when using `--no-deps`):** Explicitly install `ffmpy pyloudnorm markdown2 future tensorboard tensorboard-data-server absl-py werkzeug markdown`.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-16-lab-mmaudio-foley · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-16-lab-mmaudio-foley/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
