---
name: dflow-2b-rocm-and-cuda
description: Run Data Archetype's scratch-trained Apache-2.0 2B flow-matching generator (dflow_2b v1.03 + dinac3_96 v2.0) on AMD ROCm 10.0 or NVIDIA GPUs, including the 1-line HIP ConvRot INT8 fix, preset selection, and JSON [y0,x0,y1,x1] layout prompts.
---

# dflow_2b v1.03 — Local Python & ComfyUI Implementation Skill

Use this skill whenever an agent or developer needs a **compact (`5.2–7.1 GB` VRAM), ungated, Apache-2.0 2B text-to-image generator** with native `[y0, x0, y1, x1]` JSON spatial layout control and character-level quoted text spans on **AMD Strix Halo (`ROCm 10.0`)**, **NVIDIA GPUs (`CUDA`)**, or **Apple Silicon (`MPS`, PyTorch `>= 2.14`)**.

## 1. Decision Gate & Licensing

- **Best Fit:** Natural 35mm photography, atmospheric landscapes, vintage posters, simple quoted neon/sign text (`"OPEN LATE"`), and structured `[y0, x0, y1, x1]` graphic layouts inside **`5.23–8.67 GB` VRAM**.
- **Do NOT Use For:** Complex sci-fi/cybernetic anatomy (invents clockwork collar bibs), dense tiny multi-line body copy (occasional dropped letters like `ISSUE -> ISUE`), or sub-millimeter mechanical hands/dials. Route hero cybernetics and dense typography to `FLUX.3` or `Ideogram 4.6` (`#019`).
- **License Stack:**
  - `dflow` Python package, `model.safetensors` (`4.27 GB` BF16), `model_int8.safetensors` (`1.91 GB` ConvRot INT8), and `dinac3_96` VAE: **`Apache-2.0`**.
  - Bundled `comfyui/` custom nodes (`9` nodes, `7` workflows): **`GPL-3.0-only`**.
  - Frozen `text_encoder/` (`T5Gemma 2 270M` 12-layer taps): **Google Gemma Terms of Use**.

## 2. Five Mandatory Bench-Verified Guardrails (AMD Strix Halo ROCm 10.0)

1. **Python `>= 3.12` + `torch >= 2.13` Required:** `comfyui/nodes.py` uses PEP 695 syntax (`type InputTypes = ...`, `def _choices[E: StrEnum]`) and `requirements.txt` pins `torch>=2.13`, `transformers>=5.12,<6`, `comfy-kitchen>=0.2.40,<0.3`, `timm==1.0.26`, `torchsde==0.2.6`, `scipy>=1.17,<2`, `pillow>=12,<13`.
2. **Stock `InferencePrecision.INT8` Crashes on ROCm — 1-Line `"hip"` Fix Works:** `dflow/int8_kernels.py` hardcodes `_BACKEND = "cuda"`, raising `RuntimeError: int8 on an NVIDIA GPU runs on comfy_kitchen's CUDA kernels, which did not load here: PyTorch ROCm/HIP build`. Because `comfy-kitchen 0.2.44` already implements `"hip"` `int8_linear(..., convrot=True, convrot_groupsize=256)`, setting `dflow.int8_kernels._BACKEND = "hip"` before `from_pretrained(..., compile=True, precision=InferencePrecision.INT8)` runs in **`92.82 s` warm** (`99.67 s` cold) at **`5.23 GB` peak** (`-26.2%` memory vs `BF16`, `MAE 0.714/255`).
3. **Avoid `INT8_WEIGHT_ONLY` on Multi-Run ROCm Sessions:** Stock `INT8_WEIGHT_ONLY` took **`132.46 s`** (`+46%` slower than `BF16` eager `90.75 s`) on `832×1216` Lighthouse and stalled `> 11 min` on a second long prompt. Use either **`BF16` eager (`compile=False`)** (`90.75–104.48 s`, `7.10 GB`) or **patched `"hip"` `INT8` with `compile=True`** (`92.82 s`, `5.23 GB`).
4. **Skip `torch.compile` on `BF16` on ROCm (Unless Running Long Prompts Repeatedly):** `BF16` `compile=True` adds a `+29.9 s` cold compile (`120.61 s`) and runs `96.26 s` warm on short prompts (`+6%` slower than `90.75 s` eager) while shaving only `7.1%` on long prompts (`97.03 s` vs `104.48 s`). Conversely, `compile=True` *does* speed up `"hip"` `INT8` (`113.58 s` eager -> `92.82 s` warm compiled).
5. **Preset Selection (`Preset.BALANCED` or `Preset.SOFT` Over Default on Portraits):** On identical `seed=42` portraits, `Preset.ER_SDE_COARSE_DROP` (default) introduced forehead/collar artifacts, while `Preset.SOFT` (`Euler ancestral`, `110.96 s`) and `Preset.BALANCED` (`DPM++ 2M SDE`, `120.06 s`) produced clean hands and natural skin/fabric texture. Always double-check generated text crops on small labels.

## 3. Verified Commands & Patched ROCm Snippet

```bash
# Download ungated repo excluding 100+ gallery PNGs (~6.7 GB total)
hf download data-archetype/dflow_2b --local-dir dflow_2b --exclude "assets/*"
pip install -e dflow_2b  # requires Python >= 3.12 and torch >= 2.13
```

```python
from dataclasses import replace
import dflow.int8_kernels as ik
from dflow.pipeline import DFlowPipeline
from dflow.presets import Preset, preset_settings
from dflow.types import InferencePrecision

# ROCm INT8 fix (comfy_kitchen ships "hip" int8_linear ConvRot kernels)
ik._BACKEND = "hip"
pipe = DFlowPipeline.from_pretrained(
    "dflow_2b",
    compile=True,  # 99.7 s cold, 92.8 s warm, 5.23 GB peak on AMD Strix Halo
    precision=InferencePrecision.INT8,
)
settings = replace(preset_settings(Preset.BALANCED), width=832, height=1216, seed=42)
image = pipe('A retro diner neon sign that reads "OPEN LATE"', settings).images[0]
image.save("out.png", pnginfo=pipe.png_info(image))
```

## 4. Measured Reference Telemetry (AMD Strix Halo ROCm 10.0 · 50 Steps)

| Configuration | Resolution | Load | Cold / Warm | Peak Alloc | Notes |
| --- | --- | --- | --- | --- | --- |
| `BF16` Eager (`compile=False`) | `832×1216` | `9.67 s` | `90.75 s` / `104.48 s` | `7.10–7.11 GB` | Fastest zero-patch ROCm path |
| `BF16` Compiled (`compile=True`) | `832×1216` | — | `120.61 s` / `96.26–97.03 s` | `7.09 GB` | Cold compile `+29.9 s` |
| `INT8` Stock (`_BACKEND="cuda"`) | `832×1216` | FAIL | `RuntimeError` | — | Rejects `PyTorch ROCm/HIP build` |
| `INT8_WEIGHT_ONLY` Eager | `832×1216` | — | `132.46 s` (1st run) | `5.23 GB` | `MAE 0.691/255`; 2nd run stalled |
| `INT8` Patched (`_BACKEND="hip"`) Eager | `832×1216` | `5.71 s` | `113.58 s` | `5.25 GB` | `MAE 0.714/255` vs `BF16` |
| `INT8` Patched (`_BACKEND="hip"`) Compiled | `832×1216` | `6.54 s` | `99.67 s` / **`92.82 s`** | **`5.23 GB`** | `-26.2%` peak mem vs `BF16` |
| `BF16` Eager Wide (`Preset.BALANCED`) | `1216×832` | — | `125.82 s` | `8.67 GB` | `0 B` swap; `+0.0000 GB` post-exit GTT leak |

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-17-lab-dflow-2b · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-17-lab-dflow-2b/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
