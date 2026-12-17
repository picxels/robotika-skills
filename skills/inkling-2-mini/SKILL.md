---
name: inkling-2-mini-amd-halo-dspark-vision
description: Deploy Thinking Machines Lab Inkling-2-Mini (Apache-2.0, 26.2B 3x looped MoE + mmproj-BF16 vision + D-Spark speculative drafter) locally on AMD Strix Halo (ROCm 10.0) or NVIDIA GPUs via llama.cpp b13341+, with verified ROCm vs Vulkan speeds, D-Spark n_max=3 coding acceleration (52.2 tok/s), --reasoning-budget empty-output guardrails, and 64K long-context settings.
---

# Inkling-2-Mini (`Apache-2.0`) on AMD Strix Halo — Verified Playbook (Issue #026)

## Measured AMD Strix Halo Scorecard (`ROCm 10.0`, `llama.cpp b13341`, `UD-Q4_K_M`)
- **Backend Winner:** Official `llama.cpp b13341` **`ROCm 10.0`** beats **`Vulkan`** by **`+27%` decode** (`33.8` vs. `25.5 tok/s`) and **`+54%` prompt prefill** (`173.7` vs. `112.9 tok/s`), loading in `4.0 s`.
- **D-Spark Speculative Decoding (`dspark-Inkling-2-Mini-Q8_0.gguf`, `0.47 GB`):**
  - **CODING / JSON (`--spec-type draft-dspark --spec-draft-n-max 3 -ngld 99`):** **`45.7 tok/s`** (`temp=1.0`, `70.1%` acceptance) and **`52.2 tok/s`** (`temp=0.0`, `69.7%` acceptance — **`+43%` over ROCm base, `2.05×` over Vulkan!**).
  - **CREATIVE PROSE (`temp=1.0`):** Turn D-Spark **OFF** (`33.8 tok/s` base vs. `26.2 tok/s` at `n_max=3` and `18.3 tok/s` at `n_max=7` — copying vLLM's `7` draft tokens onto a `128`-expert MoE on unified memory saturates bandwidth!).
- **Multimodal Vision (`mmproj-BF16.gguf`, `0.60 GB`):** `289–335 tok/s` image prefill, `28.5 tok/s` vision decode; passed mirror-reflection counting (`10/10`), dense 13px monospace OCR (`10/10`), un-memorizable 5-gear kinematics + leaking-valve fault detection (`9.5/10`, honest `±2 PSI` analog dial offset), and audio spectrogram clipping diagnosis (`10/10`).
- **Long Context (`-c 72000 -np 1`):** **4/4 (100%) exact recall** across `3,833` (`463.9 pp / 30.1 tg`), `15,197` (`409.4 pp / 25.3 tg`), `30,317` (`320.6 pp / 19.7 tg`), and **`60,557` tokens (`210.1 pp / 14.0 tg`)** inside **`+18.05 GB` ΔGTT**, **`0 B` swap**, and exact **`0.00 GB` post-exit GTT leak** (`69.607 → 69.607 GB`).

## Step 1: Install Official `llama.cpp b13341+` (`ROCm 10.0`) & Download GGUFs

```bash
mkdir -p ~/inkling2-mini/{bin,models} && cd ~/inkling2-mini
curl -sL -o rocm.tar.gz \
  "https://github.com/ggml-org/llama.cpp/releases/download/b13341/llama-b13341-bin-ubuntu-rocm-10.0-x64.tar.gz"
tar -xzf rocm.tar.gz -C bin --strip-components=1 && rm rocm.tar.gz

huggingface-cli download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-Q4_K_M.gguf mmproj-BF16.gguf dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir models
```

## Step 2: Launch the Right Server Profile

### Profile A: 64K Multimodal Vision & Reasoning Server (Production-Safe!)
Always pass `-np 1` (avoids 4× default slot KV bloat) and `--reasoning-budget 1536` (prevents default unrestricted thinking from burning past `max_tokens` and returning empty `content: ""`):

```bash
LD_LIBRARY_PATH=$PWD/bin ./bin/llama-server \
  -m models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --mmproj models/mmproj-BF16.gguf \
  -ngl 99 -fa on -np 1 -c 65536 --jinja \
  --reasoning-budget 1536 \
  --reasoning-budget-message "Time to conclude with a crisp final answer." \
  --host 127.0.0.1 --port 8086
```

### Profile B: High-Speed Coding Server (`52.2 tok/s` with D-Spark `n_max=3`!)
Note: `--draft-max` was removed in `b13341`; use `--spec-draft-n-max 3` + `-ngld 99`.

```bash
LD_LIBRARY_PATH=$PWD/bin ./bin/llama-server \
  -m models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --model-draft models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 3 -ngld 99 \
  -ngl 99 -fa on -np 1 -c 32768 --jinja \
  --reasoning-budget 0 \
  --host 127.0.0.1 --port 8086
```

## Step 3: Official OpenAI-Compatible API Call (Unsloth Recommended Sampling)

```python
import json, urllib.request

payload = {
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Review this Python rate limiter for edge cases."}],
    "temperature": 1.0,  # Official Unsloth setting (use 0.0 on Profile B for 52.2 tok/s greedy code)
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "max_tokens": 2048,
}
req = urllib.request.Request(
    "http://127.0.0.1:8086/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
res = json.loads(urllib.request.urlopen(req).read())
print(res["choices"][0]["message"]["content"])
```

## Critical Production Gotchas Caught Live
1. **Never set `--spec-draft-n-max 7` on unified-memory AMD rigs** — `n_max=3` beat `n_max=7` across every workload; `n_max=7` on creative prose drops to `18.3 tok/s`.
2. **Never omit `--reasoning-budget` on low `max_tokens` clients** — hard logic prompts can consume `4,096+` hidden reasoning tokens and return `content: ""`.
3. **Avoid security-trigger words in benign document retrieval** — `"bypass passphrase"` / `"security override"` triggered a polite refusal even at `37,966` tokens; neutral phrasing (`"calibration serial"`) achieved `4/4` (`100%`) recall up to `60,557` tokens.
4. **Analog needle gauges carry `~±2%` visual drift** — great for OCR, spatial counting, schematics, and fault detection; verify fine analog needle dials digitally when exact precision matters.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-15-lab-inkling-2-mini · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-15-lab-inkling-2-mini/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
