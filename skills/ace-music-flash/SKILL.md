---
name: ace-music-v1-flash-strix-halo-rocm
description: Verified production playbook for deploying ACE Music v1 Flash (acemusic 0.2.0, 9.8 GiB) offline on AMD Strix Halo (128 GB unified memory, Radeon 8060S gfx1151, ROCm 10.0) or RTX 5090 ComfyUI — bypassing Linux's 0.5 GiB UMA carve-out trap (ACEMUSIC_AUTO_CONFIG=0 + nanovllm 4-bit = 2.53x faster TTFA & 1.98x faster wall time), fixing ROCm vLLM co-residency crashes, and tuning --loop-depth 2 vs 3.
license: Apache-2.0
metadata:
  source: https://robotikamagazine.com/issues/2026-12-14-lab-ace-music-flash
  issue: "020"
  tested_on: "AMD Ryzen AI MAX+ 395 Strix Halo (128 GB LPDDR5-8000, Radeon 8060S gfx1151, Linux 6.18, ROCm 10.0.0) · acemusic 0.2.0 (commit 6a0c54c) · torch 2.13.0+rocm10.0.0"
---

# ACE Music v1 Flash on AMD Strix Halo (ROCm 10.0) — Production Playbook

Use this skill whenever deploying **[ACE Music v1 Flash](https://acemusic.ai)** (`ACE-Music/ACE-Music-V1-Flash`, `acemusic 0.2.0`) for offline 48 kHz stereo song generation on **AMD Strix Halo (`Radeon 8060S gfx1151`)** or Linux ROCm GPUs without disturbing system Python or co-resident LLM servers — or deploying the single-file `6.92 GB` ComfyUI `int8` workflow on NVIDIA **RTX 5090**.

---

## 1. Verified AMD Strix Halo Benchmarks (Identical 45 s Vocal Track · Seed `42` · No `--abc`)

Measured co-resident beside a live `74.74 GB` `:8080` LLM server (`0 B` swap throughout; `acemusic service stop` restores byte-exact `74.74 GB` idle GTT):

| Backend & Flags | Startup | First Audio (TTFA) | Engine Wall | Speedup | LM Decode | Peak GTT Delta | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`ACEMUSIC_AUTO_CONFIG=0 --lm-backend nanovllm --bits 4 --loop-depth 2`** | **`88.2 s`** | **`31.62 s`** | **`49.05 s`** | **`1.98×`** | **`48.8 tok/s`** | **`+12.58 GB`** | **Default Winner** |
| `nanovllm --bits 4 --loop-depth 1` | ~`88 s` | `30.37 s` | `48.44 s` | `2.00×` | `48.3 tok/s` | `+12.58 GB` | **Avoid** (only `0.6 s` faster; dropped lyric word) |
| `nanovllm --bits 4 --loop-depth 3` | ~`88 s` | `38.22 s` | `56.21 s` | `1.72×` | `38.1 tok/s` | `+12.58 GB` | Best musical depth (`+0 GB` RAM) |
| `nanovllm --bits 8 --loop-depth 2` | ~`88 s` | `40.33 s` | `58.20 s` | `1.66×` | `39.9 tok/s` | `+12.73 GB` | Slower than 4-bit with negligible gain |
| `vllm` `bf16` (`--gpu-memory-utilization 0.20`) | `112.4 s` | `43.37 s` | `61.38 s` | `1.58×` | `29.6 tok/s` | `+15.71 GB` | Works on `gfx1151`, but `-25%` slower & `+3.1 GB` heavier |
| Default Auto-Config *(no `ACEMUSIC_AUTO_CONFIG=0`)* | `98.6 s` | **`79.97 s`** | **`96.88 s`** | `1.00×` | `41.9 tok/s` | staged | **Trap** (`0.5 GiB` UMA bug forces `--staged`) |

**Full-Track Throughput (`nanovllm --bits 4`, `--loop-depth 2`):**
- `60.0 s` French vocal (`no-ABC`): **`62.91 s`** (`TTFA 31.89 s`, **`0.95×` real time**).
- `60.0 s` pure instrumental (`no-ABC`): **`65.93 s`** (`TTFA 32.57 s`, **`0.91×` real time**).
- `120.0 s` English vocal + two-voice C# minor `--abc` score: **`147.38 s`** (`TTFA 59.87 s`, `0.81×` real time, `25.6 MB` 24-bit/48 kHz FLAC).
- Enabling `--abc` adds **`+11.05 s`** on a `45 s` track (`60.10 s` vs `49.05 s`).

---

## 2. Isolated Sandbox Install (AMD Strix Halo / Linux ROCm 10.0)

> **Prerequisites:** Linux x86_64 with `gcc` / `g++` (needed by Triton JIT kernels) and `~31 GB` free disk after cache cleanup (`~50 GB` peak during wheel install). Never touch system Python or `~/.bashrc`.

```bash
# 1. Create isolated sandbox and fetch standalone uv + acemusic v0.2.0 + repo
ROOT=$HOME/ace-music-lab
mkdir -p "$ROOT/bin" "$ROOT/models" "$ROOT/songs"
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/bin" UV_NO_MODIFY_PATH=1 sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/acemusic-linux-x86_64.tar.gz \
  | tar -xz -C "$ROOT/bin"
git clone --depth 1 https://github.com/ACE-Music/ACE-Music-V1-Flash.git "$ROOT/repo"

# 2. Download official 9.8 GiB Flash weights (lm 3.7G + dit 5.5G + decoder 691M)
export PATH="$ROOT/bin:$PATH"
export UV_CACHE_DIR="$ROOT/.uv-cache"
"$ROOT/bin/acemusic" download --models "$ROOT/models" --source huggingface

# 3. Install Python 3.14 ROCm 10.0 venv (bundles torch 2.13+rocm10.0 & rocm-sdk-device-gfx1151)
cd "$ROOT/repo"
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python "vllm==0.34.0rc1.dev1108+gf8b29fab4.rocm100" \
  --extra-index-url https://wheels.vllm.ai/rocm/f8b29fab414884206460fe63b983ca34fc6e3e9b/rocm100/
uv sync --inexact

# 4. Purge ~19 GB wheel cache and verify Radeon 8060S visibility
rm -rf "$ROOT/.uv-cache"
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
```

---

## 3. Launch at Full 2× Speed (Bypassing the 0.5 GiB UMA Carve-Out Bug)

```bash
ROOT=$HOME/ace-music-lab
export PATH="$ROOT/bin:$PATH"
export ACEMUSIC_PYTHON="$ROOT/repo/.venv/bin/python"
export ACEMUSIC_HOST="http://127.0.0.1:23765"

# MANDATORY ON STRIX HALO: ACEMUSIC_AUTO_CONFIG=0 disables the 0.5 GiB UMA staged fallback
ACEMUSIC_AUTO_CONFIG=0 acemusic service start \
  --port 23765 \
  --backend pytorch \
  --lm-backend nanovllm \
  --bits 4 \
  --loop-depth 2 \
  --models "$ROOT/models" \
  --out "$ROOT/songs"

# Vocal track with custom lyrics + ABC sheet music (optional --abc adds ~11s)
acemusic run "1980s synth-pop anthem, glossy Juno pads, silky female vocals, 116 BPM" \
  --lyrics-file lyrics.txt --duration 60 --seed 42 --abc \
  --score-output "$ROOT/songs/track.abc" -o "$ROOT/songs/track.flac" --json

# Pure instrumental track (omit --lyrics / --abc for fastest ~0.95x real-time render)
acemusic run "1970s Italian funk instrumental, Fender Rhodes, slap bass, live sax, 114 BPM, no vocals" \
  --duration 60 --seed 77 -o "$ROOT/songs/inst.flac" --json

# Always tear down cleanly to release 100% of unified GTT
acemusic service stop
```

---

## 4. Exact Traps Caught & Verified Fixes

1. **`acemusic hardware` reports `0.5 GiB VRAM` on 128 GB Strix Halo:** Linux exposes only the dedicated UMA carve-out in `/sys/class/drm/card0/device/mem_info_vram_total`, forcing `--staged` + `Low-VRAM mode` (`79.97 s` TTFA, `96.88 s` wall). **Fix:** Always export **`ACEMUSIC_AUTO_CONFIG=0`** and explicitly specify **`--lm-backend nanovllm --bits 4`**.
2. **ROCm `vllm` crashes when a resident server holds GTT:**
   - Error: `ValueError: Free memory on device cuda:0 (40.37/120.0 GiB) on startup is less than desired GPU memory utilization (0.45, 54.0 GiB).`
   - **Fix:** Either switch to **`--lm-backend nanovllm --bits 4`** (recommended: `+25%` faster and `3.1 GB` lighter) or pass `--gpu-memory-utilization 0.20 --kv-cache-memory-bytes 2147483648` if you specifically need `vllm`.
3. **Do not drop to `--loop-depth 1`:** Saves only `0.61 s` (`48.44 s` vs `49.05 s`) while visibly degrading lyric fidelity (skipped `"lights"` on seed `42`). Use `--loop-depth 2` (default) or `--loop-depth 3` (`+7.2 s`, `+0 GB` RAM).
4. **RTX 5090 ComfyUI fast path (alternative to CLI):** Requires ComfyUI built **Dec 11, 2026+**. Download `https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors` (`6.92 GB`) into `models/checkpoints/` and open **Templates → Music & SFX → ACE Music V1 Flash: Text to Music** (`15` steps, `CFG 1`). Note: covers, section repaint, stems, and live streaming require the standalone CLI/app.
5. **License reminder:** Code is **Apache-2.0**; weights use the **ACE Music v1 Flash Community License** (free commercial/editorial use under `$500K`/yr revenue; outputs need no attribution; UI integrations must link `ACE Music` → `https://acemusic.ai`; omit `--sheetsage2` for commercial use).
