---
name: loyal-6gb-ternary-rocm-and-cuda
description: Run LoyalAI/loyal-6gb (27B Apache-2.0 ternary GGUF, 6.15 GB, 262K context) on AMD Strix Halo ROCm, Vulkan, or NVIDIA CUDA, including the 1-line HIP warp-mask fix, Flash-Attention context breakpoint, instant coding mode, and presence_penalty guardrails.
---

# Loyal 6GB (`LoyalAI/loyal-6gb`) — Local Deployment & Guardrail Skill

Use this skill whenever an agent or developer needs a **compact (`6.15 GB` GGUF), ungated, `Apache-2.0` 27B instruction, tool-calling, and 262K long-context assistant** (`Qwen/Qwen3.8-27B` compressed to `TQ1_0` `1.69 bpw` ternary) running cleanly on **AMD Strix Halo (`ROCm`)**, **NVIDIA GPUs (`CUDA`)**, or **cross-vendor Vulkan/CPU**.

## 1. Decision Gate & Licensing

- **License:** `Apache-2.0` (`LoyalAI/loyal-6gb` weights, `llama-cpp-explicit-post.patch`, and `Qwen/Qwen3.8-27B` base). Zero non-commercial restrictions.
- **Best Fit:** Private local coding assistants (`enable_thinking=false`), strict JSON / schema formatting (`5/5` IFEval-style constraints), tool calling (`15/15` routes + irrelevance rejection), and long-document RAG (`+8.98 GB` ΔGTT at `60K` tokens, `+16.65 GB` ΔGTT at `262K` context with `q8_0` KV cache).
- **Hardware Fit:**
  - **AMD Strix Halo (`128 GB` unified, `Radeon 8060S gfx1151`, `ROCm 7.14+`):** **`16.77 tok/s`** burst decode (`11.5–12.3 tok/s` sustained server), **`241.2 tok/s`** prompt prefill, `+7.58` to `+16.65 GB` ΔGTT, `0 B` swap, `0 B` post-exit leak. Beats Vulkan (`9.54 tok/s`) by **`+75.8%`** and 16-thread CPU (`8.74 tok/s`) by **`+91.9%`**.
  - **NVIDIA GPUs (`RTX 3090 / 4090 / 5090` `24–32 GB`):** Fits full `262K` context (`+16.65 GB` with `q8_0` KV) inside `24 GB` VRAM using Loyal's native CUDA `mul_mat_vec_tq1_0` kernel.
  - **8 GB Edge (`Jetson Orin Nano Super` / `8 GB` laptops):** Weights (`6.15 GB`) + `8K–16K` runtime (`~7.6–8.1 GB`) exceed `8 GB` unified memory once OS + desktop share RAM; target `12–16 GB+` GPUs or `16–128 GB` unified systems.

## 2. Five Mandatory Bench-Verified Guardrails

1. **Stock Upstream `llama.cpp` Fails to Load `loyal-6gb.gguf`:** Unpatched binaries crash immediately with `error loading model hyperparameters: unsupported prism.hadamard.sign_mode: explicit-post`. You MUST build `ggml-org/llama.cpp` at commit `1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c` with `runtime/llama-cpp-explicit-post.patch` applied.
2. **1-Line ROCm HIP Portability Fix (`ggml/src/ggml-cuda/convert.cu:402`):** Loyal's patch hardcodes a 32-bit CUDA warp mask (`__shfl_xor_sync(0xffffffff, v, off, 32)`), which fails `hipcc` compilation on AMD ROCm with `static assertion failed due to requirement 'sizeof(MaskT) == 8'`. Replace line `402` with `llama.cpp`'s built-in helper `v += ggml_cuda_shfl_xor(v, off, 32);` (from `common.cuh:452`, which supplies 64-bit `GGML_CUDA_FULL_THREAD_MASK` on HIP while preserving `Wave Size: 32` on `gfx1151`).
3. **Flash-Attention Context Breakpoint on ROCm (`-fa off` <= 16K, `-fa on` + `q8_0` KV >= 32K):** Contrary to Loyal's generic CUDA README, passing `--flash-attn on` on short prompts on AMD Strix Halo cuts ROCm decode speed by **`-30.0%`** (`11.74 tok/s` vs `16.77 tok/s` with `-fa off`). Conversely, above `16K` context, enabling **`-fa on --cache-type-k q8_0 --cache-type-v q8_0`** lets `60K` tokens use **`+8.98 GB` ΔGTT** (actually `1.47 GB` *less* memory than `32K` `f16` at `+10.45 GB`!) and decode **47% faster** (`8.11` vs `5.50 tok/s`).
4. **Always Set `enable_thinking=false` for Coding & Exact Refactors (or `--reasoning-budget`):** With uncapped thinking (`max_tokens=1024–1200`), `loyal-6gb` spent the entire token budget inside `reasoning_content` and returned empty `""` replies (`0/3` coding passes, `78.8–110.1 s`). Setting `chat_template_kwargs: {"enable_thinking": false}` jumped coding unit tests to **`3/3` PASS in `4.07–15.65 s`** (`18.40 tok/s`, **12× faster**).
5. **Drop `presence_penalty` from `1.5` to `0.0` on Repeated IDs, Code & YAML:** Loyal's README recommends `presence_penalty=1.5` for general chat, but warns it mutates repeated tokens. Single-shot tool calls passed `15/15` at both `1.5` and `0.0`, yet on a 6-step YAML deployment checklist requiring repeated cluster/SHA strings, `presence_penalty=1.5` ran **2.32× slower** (`90.69 s` vs `39.13 s`) as the model padded verbose workarounds to avoid reusing tokens.

## 3. Verified Build & Launch Commands (AMD Strix Halo ROCm)

```bash
# 1. Download ungated model & patch files (6.15 GB) and verify SHA256
mkdir -p ~/loyal-6gb && cd ~/loyal-6gb
hf download LoyalAI/loyal-6gb --local-dir models
(cd models && sha256sum -c SHA256SUMS)

# 2. Clone pinned llama.cpp, apply Loyal patch + 1-line ROCm HIP warp-mask fix
git clone https://github.com/ggml-org/llama.cpp src/llama.cpp
git -C src/llama.cpp checkout "$(cat models/runtime/llama-cpp-base-commit.txt)"
git -C src/llama.cpp apply "$PWD/models/runtime/llama-cpp-explicit-post.patch"
python3 -c '
p = "src/llama.cpp/ggml/src/ggml-cuda/convert.cu"
s = open(p).read()
old = "v += __shfl_xor_sync(0xffffffff, v, off, 32);"
new = "v += ggml_cuda_shfl_xor(v, off, 32);"
assert old in s, "target line missing"
open(p, "w").write(s.replace(old, new, 1))
'

# 3. Compile ROCm HIP binaries for Strix Halo (gfx1151)
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S src/llama.cpp -B build-rocm -G Ninja \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_NO_VMM=ON \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build build-rocm -j 16 --target llama-server llama-cli llama-bench

# 4A. Fast Assistant / Coding Profile (<=16K context, -fa off for 16.8 t/s peak!)
LD_LIBRARY_PATH=$PWD/build-rocm/bin ./build-rocm/bin/llama-server \
  -m models/loyal-6gb.gguf --alias loyal \
  -c 16384 -ngl 99 -fa off -np 1 --jinja \
  --reasoning-format deepseek --reasoning-budget 512 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
  --host 127.0.0.1 --port 8096

# 4B. Long-Context 64K-262K RAG Profile (-fa on + q8_0 KV saves memory & boosts >32K speed)
LD_LIBRARY_PATH=$PWD/build-rocm/bin ./build-rocm/bin/llama-server \
  -m models/loyal-6gb.gguf --alias loyal \
  -c 131072 -ngl 99 -fa on --cache-type-k q8_0 --cache-type-v q8_0 -np 1 --jinja \
  --reasoning-format deepseek --reasoning-budget 512 \
  --temp 0.0 --presence-penalty 0.0 --host 127.0.0.1 --port 8096
```

---
*Visual proof, telemetry plates & full lab report: https://robotikamagazine.com/issues/2026-12-18-lab-loyal-6gb-ternary · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-18-lab-loyal-6gb-ternary/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
