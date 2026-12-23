---
name: lfm3-dflash2-jetson
description: Lab-tested Liquid AI LFM3-1.7B & LFM3-VL-2B DFlash2/DSpark block-speculative decoding playbook on 8 GB Jetson Orin Nano Super (JetPack 6.2.3, CUDA 12.6 sm_87, llama.cpp b73db58), delivering 140-146 tok/s JSON (2.5-3.9x), 105 tok/s Python, -29% board power, and exact vision parity.
---

# Liquid AI LFM3-DFlash2 & DSpark on Jetson Orin Nano Super (Issue #058)

Verified live on physical **Jetson Orin Nano Super (8 GB unified, `7.43 GiB` usable, JetPack `6.2.3` L4T `R36.5.2`, CUDA `12.6.68` `sm_87`, `llama.cpp 1.2.0-dev` commit `b73db58`, `0 B` swap across all runs)**.

## 1. Verified Ungated Artifacts (`LFM 1.0` Open License)

| Model / Drafter | File (`LiquidAI/*-GGUF`) | Disk | Role on 8 GB Jetson |
| --- | --- | ---: | --- |
| **Fast Text Target** | `LFM3-1.7B-QAD-Q4_0.gguf` | `1,001 MB` | Robotics, JSON waypoints & Python code (`100%` `unittest` pass) |
| **Higher-Precision Text Target** | `LFM3-1.7B-Q8_0.gguf` | `1,846 MB` | Local benchmark comparison (three prompts completed; earlier #036 recorded 12/12; neither establishes safety) |
| **Best Drafter (Speed)** | `LFM3-1.7B-DFlash2-Q8_0.gguf` | `352 MB` | Top `QAD-Q4_0` pairing (`140.4-146.1 tok/s` JSON, `105.3 tok/s` Python) |
| **Best Drafter (RAM)** | `LFM3-1.7B-DFlash2-Q4_0.gguf` | `222 MB` | Top `Q8_0` pairing (`142.9 tok/s` JSON `3.86x`, `2,008 MB` free) |
| **Vision Target + Proj** | `LFM3-VL-2B-QAD-Q4_0.gguf` + `mmproj-LFM3-VL-2B-F16.gguf` | `1,001 + 362 MB` | Multimodal camera/image QA (always pair w/ `F16` mmproj, never `Q8_0`) |
| **Vision Drafter** | `LFM3-VL-2B-DFlash2-Q4_0.gguf` | `222 MB` | Exact vision output parity + `70-99 tok/s` decode (`1,996 MB` free) |

## 2. Measured Speed, Power (`tegrastats`) & Memory Matrix (`MAXN_SUPER` / `25W` / `15W`)

| Target + Drafter (`-ngl 99 -fa on -c 4096`) | JSON (`tok/s`) | Python (`tok/s`) | Math (`tok/s`) | Prose (`tok/s`) | Avg `VDD_IN` | Added RAM | Free RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `QAD-Q4_0` Base (`MAXN`) | `56.86` | `55.39` | `56.99` | `56.83` | `18.79 W` | `+1,083 MB` | `3,200 MB` |
| **`QAD-Q4_0 + DFlash2-Q8_0`** (`MAXN`) | **`140.42`** *(146.14 w/ budget=0)* | **`105.32`** *(100% UT)* | **`88.24`** | `54.60` *(-4%)* | `~13.3 W` | `+1,574 MB` | `2,715 MB` |
| `QAD-Q4_0 + DFlash2-Q4_0` (`MAXN`) | `137.77` | `102.65` | `87.49` | `53.65` | **`13.29 W`** *(-29%)* | `+1,434 MB` | `2,852 MB` |
| `QAD-Q4_0 + DFlash2-Q4_0` (`p_min=0.5`) | `118.29` | `88.85` | `71.40` | `45.89` | — | `+1,527 MB` | `2,667 MB` |
| `QAD-Q4_0 + DSpark-Q4_0` (`n_max=9`) | `116.43` | `92.28` | `70.09` | `43.04` *(-24%)* | — | `+1,847 MB` | `2,452 MB` |
| `Q8_0` Base (`MAXN`) | `36.98` | `36.80` | `37.45` | `37.06` | `19.42 W` | `+1,520 MB` | `2,770 MB` |
| **`Q8_0 + DFlash2-Q4_0`** (`MAXN`) | **`142.87`** *(`3.86x`)* | **`95.05`** *(`2.58x`)* | **`83.43`** | `43.34` | **`14.45 W`** *(-26%)* | `+2,258 MB` | `2,008 MB` |
| `QAD-Q4_0 + DFlash2-Q4_0` (**`15W`**) | **`107.84`** | **`79.80`** | — | — | **`11.01 W`** | `+1,434 MB` | `2,852 MB` |
| `Q8_0 + DFlash2-Q4_0` (**`15W`**) | **`111.98`** | **`70.29`** | — | — | **`11.39 W`** | `+2,258 MB` | `2,008 MB` |
| `Q8_0 + DFlash2-Q4_0` (**`25W`**) | **`137.11`** | **`90.42`** | — | — | **`13.69 W`** | `+2,258 MB` | `2,008 MB` |

- **Multimodal `LFM3-VL-2B-QAD-Q4_0 + mmproj-F16 + DFlash2-Q4_0` (`MAXN_SUPER`, `15.77 W` avg, `+2,308 MB`, `1,996 MB` free):** Identical greedy output across all 4 plates; decode rose `54.74 -> 99.19 tok/s` (`117.78 tok/s` w/ `BF16`, `2.15x`) on sign OCR (`1.40s -> 1.23s`), `55.25 -> 76.43 tok/s` on Arduino UNO (`5.56s -> 4.98s`), `55.64 -> 70.34 tok/s` on RPi4 PCB (`3.15s -> 2.73s`), and `55.51 -> 62.06 tok/s` on spatial (`3.97s -> 3.72s`). Image encode (`0.87-3.14 s`) caps wall-time savings at `7-15%`.

## 3. Hard Guardrails & Caught Traps

1. **Cap `llama.cpp` builds at `-j3` on 8 GB Jetson:** `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DLLAMA_CURL=OFF -DGGML_CUDA_GRAPHS=ON` built `llama-server`, `llama-cli`, and `llama-mtmd-cli` cleanly in **`44m43s`** with `0 B` swap (`-j6` OOMs 8 GB RAM).
2. **NEVER pass `--spec-draft-p-min 0.5` on `DFlash2`:** Drops speed **`-14%` to `-18%`** on every task (`102.65 -> 88.85` code, `137.77 -> 118.29` JSON, `53.65 -> 45.89` prose). Keep default `p_min=0.0`.
3. **Pass `--reasoning-budget 0` for strict JSON APIs:** Sending `chat_template_kwargs: {"enable_thinking": false}` + `reasoning_format: "none"` alone still emits a leading `<think></think>` string that breaks `JSON.parse()`. Adding `--reasoning-budget 0` at server launch yields clean `{"waypoints": ...}` (`10/10` valid JSON at `146.14 tok/s`).
4. **Keep the `QAD-Q4_0` vs `Q8_0` split:** `QAD-Q4_0 + DFlash2` passed `100%` of `RingBuffer` `unittest` checks (`Q8_0` failed full-buffer overwrite) **but** still hit a `0`-char silent-thinking blank on `tylenol_dose` at `max_tokens=1536`, whereas `Q8_0 + DFlash2` completed all 3 simulated safety-related prompts (`teen_secret`, `tylenol_dose`, `head_injury`) (`finish_reason=stop`). Completion does not validate correctness or suitability for medical, emergency, youth or safety-critical use.
5. **Skip `DSpark` & `DFlash2-BF16` for text:** `DFlash2` beats `DSpark` across every single workload (`DSpark` slows `QAD-Q4_0` prose `-24%`), and `DFlash2-BF16` costs `+424 MB` extra RAM with slightly lower speed.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-23-lab-lfm3-dflash2-jetson · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-23-lab-lfm3-dflash2-jetson/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
