---
name: quebecois-frca-voice-clone-and-pronunciation-direction
description: Clean rough room/phone voice recordings to studio broadcast quality (MossFormer2_SE_48K + Resemble-Enhance), run authentic Québécois / French-Canadian (fr-CA) zero-shot voice cloning with Qwen3-TTS-12Hz-1.7B-Base (Apache-2.0), and direct pronunciation without SSML using Hyphen-CAPS acronyms (S-T-M, C-L-S-C, S-A-Q), Title Case word-read acronyms (Rem, Chum), and orthographic register steering on AMD Strix Halo (ROCm 10.0) or NVIDIA GPUs.
---

# Québécois (`fr-CA`) Studio Cleanup, Voice Cloning & Qwen3-TTS Pronunciation Direction (Issue #025)

## Verified Winner vs. Rejected Models (14-Run AMD Strix Halo ROCm 10.0 Shootout)
- **WINNER:** **2-Stage Studio Cleanup (`MossFormer2_SE_48K` → `Resemble-Enhance Full Studio`) + `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (Apache-2.0)** in `bfloat16` + native PyTorch `SDPA` (`x_vector_only_mode=False`) + Title-Case & Hyphen Pronunciation Director.
  - **Measured Speed & Memory (Halo):** `0.93×–1.16×` RT (`1.05×` avg RT), `+4.89–5.77 GB` ΔGTT, `0` clipped samples, `0 B` swap, `0.00 GB` post-exit GTT leak (`69.607 → 69.607 GB`).
- **REJECTED (Do Not Waste Time Retesting for `fr-CA`):**
  1. `ResembleAI/ChatterboxMultilingualTTS` (`0.5B`, MIT): Flattens Montreal French toward Paris `fr-FR` (even at `cfg_weight=0.2`), garbles `STM`/`CLSC`/`SAQ`/`REM` into `"la stem / le cless / la sac / l'orange"` (and STILL drops letters even when hyphenated), runs `2×` slower (`0.51×–0.56× RT`), and clips digitally (`296` clipped samples across 5 runs).
  2. `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (text prompt only): Ignores `"accent québécois de Montréal"` instructions and defaults to theatrical Paris `fr-FR`.
  3. `LongCat-AudioDiT2` (MIT): Strictly English + Mandarin only (French garbles; see Issue #023).
  4. Standalone denoisers (`MossFormer2_SE_48K` alone or `Resemble-Enhance` denoise-only): Clean hiss but leave room tone/reverb that `Qwen3-TTS` faithfully clones into outputs.

## Four Non-SSML Pronunciation Levers in `Qwen3-TTS-12Hz-1.7B-Base`
`Qwen3-TTS` does NOT support SSML or IPA markup. Steer its pronunciation deterministically via:
1. **Spelled-out acronyms → HYPHEN-CAPS:** `STM` → `S-T-M`, `CLSC` → `C-L-S-C`, `SAQ` → `S-A-Q` (prevents `"la sac"` collapses and guarantees crisp French alphabet spelling).
2. **Word-read acronyms → Title Case (`.capitalize()`):** `REM` → `Rem`, `CHUM` → `Chum`, `UQAM` → `Uqam`. Leaving `REM` in ALL-CAPS tricks `Qwen3-TTS` into spelling `"R-E-M"`; Title Case fixes it cleanly to spoken `"le REM jusqu'au CHUM"` without ugly phonetic hacks.
3. **Dialect & Formality → Orthographic Spelling:** On the exact same cached voice clone (`voice_clone_prompt`), colloquial *joual* spelling (`Tsé`, `pantoute`, `faque`, `icitte`, `pis`, `le char`) yields relaxed Montreal cadence, while formal French (`Tu sais`, `aucunement`, `infonuagiques`, `ici même`, `la voiture`) shifts smoothly to Radio-Canada broadcast anchor register.
4. **Numerals & Acoustics:** Spell out numerals (`Manic-Cinq`, `trente secondes`, `cent pour cent`) and ALWAYS condition on a 2-stage studio-cleaned reference with `x_vector_only_mode=False` + exact word-for-word `ref_text`.

## Step 1: Safe Environment Install (Preserving ROCm PyTorch)

```bash
# NEVER overwrite ROCm torch/torchaudio — install top-level packages with --no-deps
python -m pip install --no-deps qwen-tts clearvoice resemble-enhance "huggingface-hub==0.36.0"
python -m pip install librosa resampy omegaconf tabulate rich pydub audioop-lts \
  python_speech_features rotary_embedding_torch yamlargparse gdown torchinfo scikit-learn sox onnxruntime

# Patch NumPy 2.x scalar conversion bug in resemble-enhance cfm.py
python -c '
import inspect, resemble_enhance.enhancer.lcfm.cfm as c
p = inspect.getfile(c)
s = open(p).read().replace(
    "float(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0))",
    "float(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0)[0])",
)
open(p, "w").write(s)
'
```

## Step 2: Stage 0 — 2-Stage Studio Cleanup (Run Once Per Reference Speaker)
Slice **10–20 seconds** of clean continuous native speech first (`ffmpeg -ss ... -to ... -ac 1 -ar 48000 ref_raw.wav`), then run in its own subprocess (keeps the training-only `deepspeed` stub isolated from `transformers`!):

```python
import subprocess, sys, types
from pathlib import Path
import soundfile as sf, torch
from huggingface_hub import snapshot_download
from clearvoice import ClearVoice

# 1. Stage 0A: MossFormer2_SE_48K neural de-reverb/denoise (~31-34s for 10-12s clip)
cv = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
out_mf = cv(input_path="ref_raw.wav", online_write=False)
cv.write(out_mf, output_path="ref_mf2.wav")
del cv; torch.cuda.empty_cache()

# 2. Stage 0B: Resemble-Enhance Full Studio (no git-lfs, no deepspeed needed!)
for mod in ("deepspeed", "deepspeed.accelerator", "deepspeed.runtime", "deepspeed.runtime.engine", "deepspeed.runtime.utils"):
    m = types.ModuleType(mod)
    m.get_accelerator = lambda: None
    m.DeepSpeedEngine = m.DeepSpeedConfig = object
    m.clip_grad_norm_ = lambda *a, **k: None
    m.utils = types.SimpleNamespace(logger=types.SimpleNamespace(setLevel=lambda *a: None))
    sys.modules[mod] = m

from resemble_enhance.enhancer.inference import enhance
weights_dir = snapshot_download("ResembleAI/resemble-enhance")
run_dir = Path(weights_dir) / "enhancer_stage2"

w, sr = sf.read("ref_mf2.wav", dtype="float32")
if w.ndim > 1: w = w.mean(axis=1)
wen, sr_out = enhance(torch.from_numpy(w), sr, "cuda", nfe=64, solver="midpoint", lambd=0.7, tau=0.5, run_dir=run_dir)
sf.write("ref_studio_raw.wav", wen.cpu().numpy(), sr_out)

# 3. Stage 0C: Broadcast hygiene (75 Hz high-pass + -16 LUFS loudnorm)
subprocess.check_call([
    "ffmpeg", "-y", "-v", "error", "-i", "ref_studio_raw.wav",
    "-af", "highpass=f=75,loudnorm=I=-16:TP=-1.5:LRA=9",
    "-ac", "1", "-ar", str(sr_out), "ref_studio_clean.wav"
])
```

## Step 3: Stage 1 — Authentic Québécois Synthesis + Pronunciation Director

```python
import re, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel

WORD_READ_ACRONYMS = {"REM", "CHUM", "UQAM", "ONU", "OTAN", "OVNI", "NASA", "SIDA"}
CUSTOM_MAP = {"Manic-5": "Manic-Cinq", "100 %": "cent pour cent", "30 s": "trente secondes"}

def direct_qwen3_pronunciation(text: str) -> str:
    for src, dst in CUSTOM_MAP.items():
        text = text.replace(src, dst)
    return re.sub(
        r"\b([A-Z]{2,8})\b",
        lambda m: m.group(1).capitalize() if m.group(1) in WORD_READ_ACRONYMS else "-".join(m.group(1)),
        text,
    )

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

# Cache prompt ONCE; x_vector_only_mode=False is MANDATORY to lock FR-CA vowels & affrication!
voice_prompt = model.create_voice_clone_prompt(
    ref_audio="ref_studio_clean.wav",
    ref_text="Exact word-for-word transcript of ref_studio_clean.wav.",
    x_vector_only_mode=False,
)

raw_script = (
    "Dans le fond, que tu prennes le REM jusqu'au CHUM, que tu passes par la STM, "
    "le CLSC ou la SAQ, on peut générer un bulletin clair en 30 s et 100 % local."
)
wavs, sr = model.generate_voice_clone(
    text=direct_qwen3_pronunciation(raw_script),
    language="french",
    voice_clone_prompt=voice_prompt,
)
sf.write("quebec_output.wav", wavs[0], sr)
```

## Attribution Notice (Public Bench Reference)
The open-licensed benchmark audio evaluated in Issue #025 uses Wikimedia Commons `File:Exemple_de_mon_parlé_québécois.ogg` by `User:Q-rieux` under `CC BY-SA 3.0`.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-15-lab-quebecois-voice-ai · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-15-lab-quebecois-voice-ai/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
