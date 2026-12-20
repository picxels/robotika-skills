---
name: flung-8b
description: "Run Black Forest Labs FLUNG 8B (black-forest-labs/flung-8b, 9.03B total / 8.49B non-embedding variational flow language model, 18.06 GB BF16, CC BY-NC 4.0) locally on AMD Strix Halo ROCm and NVIDIA GPUs with the transformers 5.27+ use_kernels=False fix, steps=32 early-stop sweet spot (12/13 pass, +40% prose speed), and math scratchpad guardrails."
---

# Black Forest Labs FLUNG 8B — Parallel Block Language Flow Playbook

Use this skill whenever an agent or developer wants to run, benchmark, or experiment locally with **Black Forest Labs' `black-forest-labs/flung-8b`** (`arXiv:2612.06003`) — a **variational flow-matching language model** trained from scratch on ~1T open tokens that denoises **128-token blocks in parallel** from continuous Gaussian noise on the unit sphere (`d_model=3584`, `depth=34`, `n_heads=56`, `vocab_size=151936`, `16,384` max context).

## 1. Decision Gate, License Firewall & Measured Silicon Profile

- **License Firewall (`RED` Commercial Gate — R&D Only):**
  - **Weights & modeling code (`black-forest-labs/flung-8b`):** **`CC BY-NC 4.0`** (strictly non-commercial research; do **not** ship inside commercial apps, SaaS backends, or client deliverables).
  - **Tokenizer:** Qwen3 tokenizer (`Apache-2.0`).
- **Measured Footprint (AMD Strix Halo `128 GB` LPDDR5-8000 · Radeon 8060S `gfx1151` · `torch 2.13.0+rocm10.0.0` · `HIP 7.15.26333` · `transformers 5.27.1`):**
  - **Checkpoint size:** `18,064,204,440` bytes (**`18.06 GB`** decimal / **`16.82 GiB`** `model.safetensors`, commit `38e2406e4850e04e78f2032a7ad4c07e57ce81fe`).
  - **Parameters:** `9,032,087,168` (`9.03B`) total (`8,487,548,544` non-embedding trunk + `544,538,624` sphere-normalized input embedding table; `output_head` is `544,690,560` untied).
  - **Cold load & memory:** **`3.56 s`** load · **`+17.125 GiB`** idle GTT (`16.912 GiB` `torch.cuda.memory_allocated()`) · **`+22.279 GiB`** peak GTT (`20.694 GiB` max allocated across 512-token multi-block runs) · **`0 B` swap** · **`+0.0000 GiB` (`0 B`) post-exit GTT leak** (`14,811,136 -> 14,811,136` bytes). Fits cleanly on **`24 GB–32 GB` GPUs** (`RTX 3090 / 4090 / 5090`) and **`>= 32 GB` unified-memory systems** (`AMD Strix Halo`).
- **Why Parallel Flow Beats the 1-Token BF16 Memory-Bandwidth Wall:**
  - On the exact same `9.03B` BF16 weights on Radeon 8060S (`~206 GB/s` achieved DRAM bandwidth), a `seq_len=1` forward pass takes **`87.95 ms`** (**`11.37 tok/s` BF16 autoregressive ceiling**).
  - A full **`seq_len=128`** parallel block forward pass takes **`152.62 ms`** (+ `39.48 ms` `clean_estimate` at `top_p=0.9`, or `26.86 ms` at `top_p=1.0`) — processing **128 tokens simultaneously costs only `1.74×` (`2.18×` with clean estimate) a single-token pass**.
  - Whenever early-stop (`stable_stop=4`) locks a 128-token block in `7–17` steps (typical on structured Python code, JSON, and step-by-step math), FLUNG 8B delivers **`22.1–34.7 tok/s`** (`38.5 tok/s` at `16+ES=2`) — **`2.0×–3.0×` faster** than the `11.37 tok/s` 1-token BF16 bandwidth ceiling on the same hardware (and faster than a half-size `4.2B` BF16 eager PyTorch model measured at `15.98 tok/s`).

## 2. Six Mandatory Bench-Verified Guardrails

1. **`transformers >= 5.27` Crash Fix (`use_kernels=False`):**
   - Stock `AutoModel.from_pretrained("black-forest-labs/flung-8b", trust_remote_code=True, dtype=torch.bfloat16)` works on `transformers==4.57.6`, but **crashes immediately on `transformers 5.27+`** with:
     `ValueError: Kernels are not available. Please install a compatible version (0.19.1 <= version < 0.20.0), e.g. pip install kernels==0.19.1`
   - **Fix:** Pass **`use_kernels=False`** directly to `AutoModel.from_pretrained(...)` (zero extra packages needed; uses PyTorch native `F.scaled_dot_product_attention` cleanly on both AMD ROCm and NVIDIA CUDA).
2. **Use `steps=32, stable_stop=4` as Your All-Round Sweet Spot (`12/13` Pass, `+40%` Faster Prose):**
   - On open-ended prose, `SDE_GAMMA=5.0` fresh noise backtracking keeps flipping 1–2 competing synonym tokens out of 128 until late in the schedule (`46.75–53.0` steps/block under default `steps=64, stable_stop=4`, running `9.49–13.59 tok/s`).
   - Switching to **`steps=32, stable_stop=4`** boosts 512-token prose throughput **`+40%`** (`13.59 -> 19.03 tok/s`, `26.9 s` vs `37.7 s`) AND scored **`12/13`** on our live suite (**`4/4` Math**, **`4/4` live `exec()` Python unit tests** including quote-escaped `is_balanced` where `64+ES=4` tripped an unterminated quote literal `3/4`, and **`4/5` IFEval**).
3. **Never Suppress Chain-of-Thought on Multi-Step Arithmetic (`"Answer briefly"` Trap):**
   - When asked BFL's train-schedule question (`9:40 -> 13:15` = `215` min) normally, FLUNG 8B writes out the minute conversions across ~153–179 tokens and nails **`\boxed{215}` (`4/4` math tasks passed)** at `22–26 tok/s`.
   - When we appended **`"Answer briefly."`**, FLUNG tried to draft a 7-token final answer (`"The trip lasts 295 minutes."`) in a **single parallel gulp (`13` steps)** without intermediate arithmetic tokens — hallucinating **`295` instead of `215`**. Parallel block denoising still needs visible scratchpad tokens in earlier positions to anchor multi-step math!
4. **Know the Step-Count Cliff (`16` vs `8` Steps):**
   - `steps=16, stable_stop=2` reaches **`33.45–38.48 tok/s`** (`53.3 tok/s` on short Python `top_k_words` in `5` steps!) and holds **`10/13`** (`3/4` math, `3/4` code, `4/5` IFEval — modular arithmetic `17^3 mod 19` and escaped-string `is_balanced` break).
   - `steps=8, stable_stop=0` (`50.1–64.8 tok/s`) **collapses below the distillation horizon (`7/13`)**, turning long essays into `:**:**:` markdown static and `def put(self(self, key int int` syntax errors. Never drop below `steps=16` (`steps=32` recommended).
5. **Short Single-Sentence Replies Pay a Fixed `128`-Token Block Floor:**
   - Because `BLOCK_SIZE = 128` is fixed at training/serving time, a 27-token 3-bullet reply with competing prose synonyms (`51` steps at `64+ES` or `32` steps at `32+ES`) still evaluates full 128-wide blocks (`2.3–4.9` useful `tok/s`), whereas deterministic 36-token raw JSON locks in **`7` steps (`1.76 s`, `20.4 tok/s`)**.
   - Setting **`top_p=1.0`** skips `logits.sort(dim=-1)` over `[1, 128, 151936]` in `top_p_mask`, cutting `clean_estimate` latency by **`32%` (`39.48 ms -> 26.86 ms`, `-12.6 ms/step`)**.
6. **Exact Word-Count Constraints Still Drift:**
   - Despite denoising all 128 positions together (which helped it nail `4/4`-line `F-L-O-W` acrostic poems, banned-word battery explanations, raw JSON, and 3-bullet non-bold rules), FLUNG 8B missed strict `"EXACTLY 25 words"` (`35` words at `64+ES4`, `37` words at `32+ES4`) because BPE subword blocks do not enforce a hard whitespace word counter. Validate exact word counts in Python when required.

## 3. Measured Sampler & Roofline Reference Table (AMD Strix Halo ROCm)

| Mode / Workload | Steps Used / Block | Measured Speed (`useful tok/s`) | Quality (`13`-Task Suite) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`seq_len=1` BF16 Roofline** *(same 9.03B weights)* | 1 pass / tok | `11.37 tok/s` (`87.95 ms`) | — | Memory-bandwidth wall (`~206 GB/s` LPDDR5-8000) |
| **`steps=64, stable_stop=0`** *(no early stop)* | `64.0` | `7.17–9.99 tok/s` | Paper baseline | Full 64-step schedule (`2.0` raw block tok/fwd) |
| **`steps=64, stable_stop=4`** *(BFL default)* | `7–17` (code/math)<br>`46.8–53` (prose) | **`22.2–34.7 tok/s`** (code/math)<br>`9.49–13.59 tok/s` (prose) | **`11/13`** (`4/4` math, `3/4` code, `4/5` IFEval) | Fast on structured tasks; SDE noise delays prose ES |
| **`steps=32, stable_stop=4`** *(recommended)* | `7–16` (code/math)<br>`29.0–32` (prose) | **`21.4–34.3 tok/s`** (code/math)<br>**`13.0–19.03 tok/s`** (prose) | **`12/13`** (`4/4` math, **`4/4` code**, `4/5` IFEval) | **Best overall setting (`+40%` faster 512-tok prose)** |
| **`steps=16, stable_stop=2`** *(fast draft)* | `5–16` | **`33.45–53.26 tok/s`** | **`10/13`** (`3/4` math, `3/4` code, `4/5` IFEval) | Usable for fast drafts & simple helper functions |
| **`steps=8, stable_stop=0`** *(broken cliff)* | `8.0` | `38.0–64.8 tok/s` | **`7/13`** *(FAIL — `:**:` collapse)* | Below flow-map distillation limit — do not use |

## 4. Copy-Paste Setup & Inference (AMD ROCm & NVIDIA CUDA)

```bash
# Isolated uv venv (works on NVIDIA CUDA 12.8+ and AMD ROCm 6.4+ / PyTorch 2.13+rocm10.0)
mkdir -p ~/flung-8b-lab && cd ~/flung-8b-lab
uv venv .venv && source .venv/bin/activate
# Install your platform's PyTorch first, then transformers + safetensors + huggingface_hub:
uv pip install "transformers>=4.57.6" safetensors accelerate huggingface_hub
```

```python
import time
import torch
from transformers import AutoModel, AutoTokenizer

REPO = "black-forest-labs/flung-8b"  # CC BY-NC 4.0 (non-commercial research only)

tokenizer = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
# Pass use_kernels=False for transformers >= 5.27 compatibility (graceful fallback for 4.57.x)
try:
    model = AutoModel.from_pretrained(
        REPO, trust_remote_code=True, dtype=torch.bfloat16, use_kernels=False
    ).to("cuda").eval()
except TypeError:
    model = AutoModel.from_pretrained(
        REPO, trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda").eval()

# Recommended sweet spot: steps=32, stable_stop=4 (+40% faster prose, 12/13 accuracy)
# Keep step-by-step reasoning allowed on math (do NOT force 1-sentence "Answer briefly" on arithmetic)
messages = [
    {
        "role": "user",
        "content": "A train leaves at 9:40 and arrives at 13:15. How long is the trip in minutes?",
    }
]

torch.cuda.synchronize()
t0 = time.perf_counter()
out = model.generate_chat(
    messages,
    tokenizer,
    steps=32,
    stable_stop=4,
    temperature=0.3,
    top_p=0.9,       # Set top_p=1.0 to shave an extra ~12.6 ms/step (skips 151,936-vocab sort)
    max_new_tokens=512,
    seed=1973,
)
torch.cuda.synchronize()
dt = time.perf_counter() - t0

print(out["text"])
print(f"\n[{out['n_tokens']} tokens in {dt:.2f}s = {out['n_tokens']/dt:.1f} tok/s | {out['nfe_per_block']:.1f} steps/block]")
```

---
*Visual proof, Polaroid denoising trajectory & full report: https://robotikamagazine.com/issues/2026-12-07-flung-8b · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-07-flung-8b/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
