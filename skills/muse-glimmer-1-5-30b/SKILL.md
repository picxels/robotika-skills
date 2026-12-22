---
name: muse-glimmer-1-5-30b
description: Lab-tested Meta Muse Glimmer 1.5 (Apache-2.0, 29.6B dense multimodal + 1.8B ViT-G/14 mmproj + 1.88 GB DFlash-2 drafter) playbook on AMD Strix Halo ROCm 7.14 with llama.cpp 1.2.0-dev (3d945ca), covering 6.01x tool-call and 4.05x coding speedups, GTT memory budgets, xhigh reasoning truncation fixes, and rotated-metal PCB OCR traps.
---

# Meta Muse Glimmer 1.5 (30B Multimodal + DFlash-2) Playbook (Issue #055)

Verified on **AMD Strix Halo (`gfx1151`, 128 GB unified, ROCm 7.14, `llama.cpp 1.2.0-dev` commit `3d945ca` with merged `PR #35153`)** co-resident beside an idle `63.16 GiB` server (`0 MiB` swap, **`+0.0000 GB` (`0 B`)** post-exit GTT leak across 7 phases).

## 1. Verified Ungated Artifacts (`Apache-2.0`, Commercial-Safe)

| File (`meta-models/Muse-Glimmer-1.5-30B-GGUF`) | Disk Size | Role |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `15.69 GB` (`14.61 GiB`) | 29.6B QAD INT4 (`group_size=256`, `52` layers `3:1` SWA-2048/global) |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `1.88 GB` (`1.75 GiB`) | 5-layer `DFlash-2` block-diffusion drafter (`block_size=16`, `n_extract=5`) |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `1.66 GB` (`1.55 GiB`) | `1.8B` ViT-G/14 perception encoder (images + FFmpeg video) |

## 2. Measured AMD Strix Halo ROCm 7.14 Speed & GTT Matrix

- **Baseline (`INT4-Q4_K`, `-fa on -c 8192 -ngl 999 -np 1`):** `5.03 s` load, `+14.41 GiB` idle / `+14.46 GiB` peak GTT (`0 MiB` swap). Uniform bandwidth-bound decode across all tasks: **`13.42 tok/s`** tool calls (`304.6 tok/s` pp, `14.93 s`), **`13.50 tok/s`** Python coding (`198.6 tok/s` pp, `22.75 s`), **`13.53 tok/s`** math (`49.34 s`), **`13.52 tok/s`** prose (`50.47 s`). Disabling FlashAttention (`-fa off`) slowed prefill **`-21.3%`** (`198.6 -> 156.2 tok/s`) and decode (`13.50 -> 13.10 tok/s`).
- **With `DFlash-2` (`--model-draft ... --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999`):** `6.08 s` load, `+16.74 GiB` idle / `+16.88 GiB` peak GTT (`+2.33 GiB` over base; `llama.cpp` maps `draft-dflash` to `draft-dflash2`, `mask_token_id=201818`):
  - **JSON Tool Call (`set_gpio_pin`):** **`80.63 tok/s`** (**`6.01x`**, `5.20 s` total, `153/195` = `78.5%` draft accept).
  - **Python Coding (`merge_intervals` + `is_balanced`):** **`54.72 tok/s`** (**`4.05x`**, `6.43 s` total, `262/570` = `46.0%` accept; live `exec()` unit tests PASS).
  - **32K Context Coding (`-c 32768 -ctk q8_0 -ctv q8_0`):** **`49.39 tok/s`** (**`3.66x`**, `7.19 s`, `260/570` = `45.6%` accept) in **`+16.81 GiB`** GTT (only `+0.07 GiB` over 8K!).
  - **Math & Logic (`215 min`, `11 mod 19`, `48 km/h`):** **`43.05 tok/s`** (**`3.18x`**, `15.15 s`, `511/1470` = `34.8%` accept, `3/3` exact).
  - **350-Word Prose:** **`19.70 tok/s`** (**`1.46x`**, `34.61 s`, `436/3495` = `12.5%` accept).
- **Multimodal Vision & Native Video (`--mmproj ...`):**
  - `+Vision (--image-max-tokens 4096) + DFlash-2`: `7.14 s` load, `+19.80 GiB` idle / `+20.28 GiB` peak GTT (`0 MiB` swap). Arduino UNO `1754x1240` diagram (`2,831` prompt tok, `94.4 tok/s` pp, `43.63 tok/s` tg): **`4/4` exact in `47.30 s`**. Raspberry Pi 4 PCB `1280x855` (`1,594` prompt tok, `128.3 tok/s` pp, `26.62 tok/s` tg): `79.71 s` (`FCC`, `IC`, copyright, all ports/GPIO exact; misread rotated SoC `2711ZPKFSB06B0T` as `BCM2711C0MGA1`, and `BCM2711C0` at `--image-max-tokens 1024`).
  - Native MP4 Video (`llama-mtmd-cli --video`, `1280x720` `8 s` clip @ `1 fps` = 8 frames, `--image-max-tokens 1024`): `31.47 s` ViT-G/14 encode (`2.9–3.7 s/frame`), **`179.93 s`** total at `-n 4096` (no DFlash in `llama-mtmd-cli`). Tracked HUD counters `203 -> 6,927`, IDs `29 -> 83`, `Trains: 0`, `03:08 -> 02:58` LED countdown, `clock #22 47%` false positive; misread `THE TEMPLE BAR` as `THE TEMPLAR BAR`.

## 3. Mandatory Production Guardrails & Traps

1. **Silent Blank Output at Default `xhigh` (`512`) Reasoning Budget:** Without `chat_template_kwargs.reasoning_effort`, Muse Glimmer 1.5 defaults to `xhigh` (`Reasoning strength: 512`) and burns short `max_tokens` inside `reasoning_content` (`to=self`), returning **`finish_reason: "length"` and `"content": ""`** (`max_tokens=256` on `17 * 19` returned 0 visible chars). Always set `"chat_template_kwargs": {"reasoning_effort": "low"}` for fast structured replies or keep `max_tokens >= 2048`.
2. **`llama-mtmd-cli --video` Rejects `--chat-template-kwargs` & Fails at `-n 2048`:** `llama-mtmd-cli` errors on `--chat-template-kwargs` and runs at `Reasoning strength: 512`. At `-n 2048`, our 8-frame video run spent **`206.3 s`** in `to=self` and returned **zero user output**. Always pass **`-n 4096`** on `llama-mtmd-cli --video`.
3. **`PR #35153` vs `PR #35154` in `llama.cpp`:** Mainline `3d945ca` includes `PR #35153` (`mtmd_graph_muse_glimmer` + FFmpeg video), while `PR #35154` (`--cache-type-k-swa` / `--cache-type-v-swa` `q4_1` global + `f16` SWA KV) is still an open PR (`#35154`). Use `-ctk q8_0 -ctv q8_0` on current mainline builds.
4. **Rotated Brushed-Metal OCR Trap:** Always rotate upright and tight-crop low-contrast laser-etched metal chips (`2711ZPKFSB06B0T`) before querying, or the model will substitute a plausible catalog SKU (`BCM2711C0MGA1`) from training memory.

## 4. Verified Build & Server Commands (AMD Halo ROCm 7.14)

```bash
cmake -S src/llama.cpp -B build-rocm -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-7.14/lib/llvm/bin/clang \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-rocm -j 16 --target llama-server llama-cli llama-mtmd-cli

./build-rocm/bin/llama-server \
  -m models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 \
  --model-draft models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  -ngl 999 -fa on -c 32768 -ctk q8_0 -ctv q8_0 -np 1 --host 127.0.0.1 --port 8198
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-22-lab-muse-glimmer-1-5-30b · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-22-lab-muse-glimmer-1-5-30b/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
