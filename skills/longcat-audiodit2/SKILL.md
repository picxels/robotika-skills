---
name: longcat-audiodit2-rocm-tts
description: Deploy and run Meituan LongCat-AudioDiT2 (100% MIT — NAR-3.5B & AR-2.5B in 16-step NFT and 2-step DMDR) natively on AMD Strix Halo (ROCm 10.0, bfloat16 Flash SDPA up to 30.06x real-time) or NVIDIA RTX 5090, including the 4.40x BF16 fix over stock float32 CLI, English digit-to-words preprocessing, and the 27.2x AR-2.5B cross-lingual EOP hang fix.
---

# LongCat-AudioDiT2 (100% MIT) — Verified Deployment Playbook (AMD Strix Halo ROCm 10.0 & RTX 5090)

Bench-verified across all **4 ungated MIT checkpoints** (`NAR-3.5B` `nft`/`dmdr` and `AR-2.5B` `nft`/`dmdr`) on **AMD Ryzen AI MAX+ 395 Strix Halo (`Radeon 8060S gfx1151`, `128 GB` unified memory, ROCm `10.0.0`, PyTorch `2.13.0+rocm10.0.0`, `torchaudio 2.11.0+rocm10.0.0`, `transformers 4.57.6`)** co-resident beside an active `69.61 GB` background LLM server (`0 B` swap, `0` clipped samples across 20 runs, `0.00 GB` post-exit GTT leak).

## 1. Quick Checkpoint Decision Matrix (AMD Strix Halo · `bfloat16` Flash SDPA)

| Checkpoint (`meituan-longcat/...`) | Steps | Typical Halo `RTFx` | Peak `RTFx` | Peak Δ GTT | Best Use Case |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`LongCat-AudioDiT2-NAR-3.5B` / `dmdr`** | **2** | **`20.1×–28.5×`** | **`30.06×`** | `+16.2–17.2 GB` | **Default winner** — `0.34–0.96 s` cloning, voiceovers, dialogue |
| `LongCat-AudioDiT2-NAR-3.5B` / `nft` | 16 | `2.18×–3.43×` | `3.43×` | `+8.7–9.6 GB` | Offline max-craft mastering (`4.40×` faster in `bf16` vs stock `fp32`) |
| `LongCat-AudioDiT2-AR-2.5B` / `dmdr` | 2 | `3.04×–3.51×` | `3.51×` | `+7.8–8.3 GB` | Compact low-RAM or streaming block emission |
| `LongCat-AudioDiT2-AR-2.5B` / `nft` | 16 | `0.59×–0.65×` | `0.65×` | `+7.6–8.0 GB` | Only if testing AR teacher directly (watch cross-lingual EOP trap!) |

- **Supported languages:** **Strictly English (`en`) and Mandarin Chinese (`zh`)** (including stellar Mandarin ↔ English zero-shot voice cloning). Do **not** use out-of-the-box for French (incl. Québécois), Spanish, Romanian, or Japanese — live testing confirmed severe accent/phoneme breakdown despite `UMT5` tokenization (use `Qwen/Qwen3-TTS-12Hz-1.7B-Base` or `ResembleAI/chatterbox` for European/Québécois voices, or train a PEFT LoRA).

---

## 2. Isolated AMD Strix Halo ROCm 10.0 Setup (`transformers 4.57.6` + `--no-deps`)

```bash
# 1. Create isolated sandbox & clone official MIT repo
ROOT=$HOME/robotika-lab/longcat-audiodit2
mkdir -p "$ROOT" && cd "$ROOT"
git clone --depth 1 https://github.com/meituan-longcat/LongCat-AudioDiT2.git

# 2. Reuse your ROCm 10.0 PyTorch venv — CRITICAL: ALWAYS install with --no-deps!
#    (LongCat requires transformers<5; --no-deps prevents pip overwriting ROCm torch/torchaudio!)
source .venv/bin/activate
python -m pip install --no-deps \
  torchdiffeq==0.2.5 "transformers==4.57.6" "huggingface-hub==0.36.0" "tokenizers==0.22.1" \
  accelerate safetensors einops soundfile sentencepiece scipy protobuf num2words
python -m pip install --no-deps --no-build-isolation -e ./LongCat-AudioDiT2

# 3. Verify ROCm PyTorch + native gfx1151 Flash SDPA in bfloat16
python -c "
import torch, torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
print('torch:', torch.__version__, 'hip:', torch.version.hip, 'cuda_ok:', torch.cuda.is_available())
q = torch.randn(1, 8, 128, 64, device='cuda', dtype=torch.bfloat16)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    print('gfx1151 Flash SDPA bf16 OK:', F.scaled_dot_product_attention(q, q, q).shape)
"
```

---

## 3. Production Python Inference (`bfloat16` + English Digit Expander)

**NEVER use the stock `longcat-audiodit infer` CLI on AMD Strix Halo for speed** — `cli.py` line 251 hardcodes `torch_dtype=torch.float32`, disabling Flash SDPA (`20.70 s` vs `4.70 s` on 16-step = **`4.40×` slower**; `1.69 s` vs `0.73 s` on 2-step = **`2.31×` slower**).

```python
import re, soundfile as sf, torch
from num2words import num2words
from transformers import AutoTokenizer
from longcat_audiodit import LongCatAudioDiT

def expand_english_numbers(text: str) -> str:
    """LongCat-AudioDiT2 has no English TN: raw '24' garbles into 'part-furt' unless spelled out!"""
    text = re.sub(r"([A-Za-z])(\d+)", r"\1 \2", text)
    def _rep(m):
        s = m.group(0)
        if "." in s:
            a, b = s.split(".", 1)
            return f"{num2words(int(a))} point " + " ".join(num2words(int(c)) for c in b)
        return num2words(int(s))
    return re.sub(r"\b\d+(?:\.\d+)?\b", _rep, text)

REPO = "meituan-longcat/LongCat-AudioDiT2-NAR-3.5B"
SUBFOLDER = "dmdr"  # "dmdr" = 2-step (20–30x RT); "nft" = 16-step (3.4x RT)

# Load in bfloat16 to activate native gfx1151 / Blackwell Flash SDPA!
# (Use dtype=torch.float32 ONLY if you need -57.4 dB vs -51.4 dB ultrasonic floor above 10 kHz.)
model = LongCatAudioDiT.from_pretrained(REPO, subfolder=SUBFOLDER, dtype=torch.bfloat16).to("cuda").eval()
model.vae.to_half()
tokenizer = AutoTokenizer.from_pretrained(REPO, subfolder=SUBFOLDER)

text = expand_english_numbers("AMD Strix Halo hit real-time synthesis at 24 kilohertz with AudioDiT2.")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    # Optional: pass prompt_audio="ref.wav", prompt_text="Exact transcript." for zero-shot cloning
    speech = model.synthesize(text, tokenizer=tokenizer, seed=2026)

sf.write("output.wav", speech.waveform.float().cpu().numpy(), speech.sample_rate)
```

---

## 4. Critical Pitfalls & Verified Fixes

1. **Stock CLI `float32` Slowdown (`4.40×` on 16-step, `2.31×` on 2-step):**
   - Root cause: `cli.py:251` hardcodes `torch_dtype=torch.float32`, forcing `core/modules.py:539` off `SDPBackend.FLASH_ATTENTION`.
   - Fix: Use the Python API above with `dtype=torch.bfloat16` + `torch.autocast("cuda", dtype=torch.bfloat16)`.
2. **Raw Arabic Digits & Alphanumerics Garbled (`"24"` → `"part-furt"` / `"AudioDiT2"` → `"audio did tar"`):**
   - Root cause: `synthesis.py:normalize_text()` only strips quotes and lowercases.
   - Fix: Always run English scripts through `expand_english_numbers()` (`num2words`) before `synthesize()`.
3. **`AR-2.5B` Cross-Lingual `407.89 s` Hang (`max_eop_retries` Retry Storm):**
   - Root cause: When a slower Mandarin prompt clones into English, `synthesis.py:122` inflates `duration` up to `1.5×`, setting `min_gen_blocks` past the natural English sentence end and causing `ar_flow.py` to spin up to `10 × 20` premature-EOP retries.
   - Fix: Either use **`NAR-3.5B dmdr`** (`0.58 s` cross-lingual!) or call `model.generator.sample_generator_cfg(..., min_gen_blocks=2, max_eop_retries=1, max_block_eop_retries=2)` (verified **`407.89 s` → `15.01 s`, `27.2×` faster**!).
4. **Post-Exit GTT Accounting:**
   - Inside Python, PyTorch's ROCm caching allocator holds `~7 GB` cached until process exit; once the script exits, Halo GTT returns to exact idle baseline (`0.00 GB` leak).

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-11-longcat-audiodit2 · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-11-longcat-audiodit2/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
