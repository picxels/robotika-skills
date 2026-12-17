---
name: code-any-shape-4b-parametric-cad
description: >
  Convert a single image of a mechanical part, architectural prop, furniture item,
  or consumer product into clean, editable GeoFunc Python code and compile it to
  a 3D GLB mesh inside a Landlock + seccomp sandboxed Blender 5.0.1 runtime using
  Dyfcalid/code-any-shape-4b (Apache-2.0) on AMD ROCm 10.0 or NVIDIA CUDA.
---

# Code-Any-Shape-4B Parametric CAD Skill (Robotika Lab Tested #029)

Use this skill when generating **editable parametric 3D CAD / Blender Python programs** from a single object image — and editing top-level constants to rebuild `.glb` variations in `~2–4 s`.

## When to Use vs. Skip

- **USE** for mechanical parts (`gear`), architectural structures (`phone_booth`, frames, shelves, kiosks), consumer products (`skateboard`, electronics, furniture), revolved decorative objects (`candlestick`), stylized lathed figures (`penguin`), **serial kinematic assemblies** (`6-DOF industrial robot arm`: `37.1K` tris, `135` lines, editable `Vector()` poses), and **articulated mechanical rigging blockouts** where a 60-second Python edit exposes live parameters like `CARRIAGE_Z` and `FORK_LEN`.
- **SKIP** for complex sculpted human characters, portraits, hair, drapery, ornate statues (Kiri-9 clay hit `tube_1..179` loop; RGB became a hollow mannequin), and **hero multi-subsystem vehicles** (our futuristic forklift showdown proved **`Direct3D-V3 1.1` (Issue #021, MIT)** crushes static hero vehicles at `6.64M` tris with roller chains & 360° occluded symmetry vs. 4B yaw/mirror drift). Route sculpted figures & hero vehicles to **`Direct3D-V3 1.1` (Issue #021)**.

## Verified Environment Setup (AMD ROCm 10.0 or NVIDIA CUDA)

```bash
mkdir -p ~/code-any-shape-lab && cd ~/code-any-shape-lab
git clone --depth 1 https://github.com/dyfcalid/code-any-shape.git repo

# On AMD ROCm 10.0: install with --no-deps inside an existing PyTorch+ROCm venv!
# Requires transformers >= 5.20 (native qwen3_5 support; verified on transformers 5.27.1).
pip install --no-deps -e ./repo geofunc==1.0.1 trimesh

# Optional curve helper (NOTE: GPL-2.0-or-later — omit for strict Apache-2.0 commercial stacks!)
# pip install --no-deps geofunc-extra-objects==1.0.1

# Install exact Blender 5.0.1 required by geofunc's sandbox manifest
curl -L -o blender-5.0.1-linux-x64.tar.xz \
  https://download.blender.org/release/Blender5.0/blender-5.0.1-linux-x64.tar.xz
tar -xf blender-5.0.1-linux-x64.tar.xz
export GEOFUNC_BLENDER="$PWD/blender-5.0.1-linux-x64/blender"

# Mandatory sandbox health check (verifies 131 files + Landlock ABI 7 + seccomp-bpf)
geofunc doctor
```

## Step 1: Preprocess Busy Photos Before Inference

`Code-Any-Shape-4B` expects a **`518×518` gray object on pure black** (`fg_ratio = 1/1.2`).
1. If the source photo has a real-world background, cut it out to RGBA first using **`fastforks.matting.load("birefnet")`** (MIT, `263 ms`, Issue #028).
2. Normalize the RGBA cutout via `code_any_shape.images.prepare_image(path)`.

## Step 2: Generate Parametric GeoFunc Python & Build GLB

**Mandatory Guardrails Learned on Bench:**
1. **`transformers 5.27+` on ROCm:** Explicitly pass `use_kernels=False` on `AutoModelForImageTextToText.from_pretrained` (prevents `ValueError: Kernels are not available`).
2. **LoopStop Blind-Spot Cap:** Set **`max_new_tokens=3072`** for simple CAD props (`149–884` tok) or **`4608`** for complex industrial machines like robot arms and forklifts (`3,506–3,966` tok)! Upstream's exact-token `is_looping()` misses incrementing loops (`tube_1..179`, `box_24..38`).
3. **Sampled Loop Escape:** If greedy (`temperature=0.0`) hits `finish == "length"`, retry with **`temperature=0.6, top_p=0.95`** (broke our forklift clay loop on Seed 1 in `3,966` tok).
4. **Symmetry Audit (`gf.mirror`):** Remember `gf.mirror(x)` defaults to **`plane="X"`** (front-to-back). On multi-subsystem vehicles, verify left-right mirrors pass `plane="Y"`!

```python
import os
from transformers import AutoModelForImageTextToText

_orig = AutoModelForImageTextToText.from_pretrained
AutoModelForImageTextToText.from_pretrained = classmethod(
    lambda cls, *a, **kw: _orig(*a, **{**kw, "use_kernels": False})
)

from code_any_shape.model import CodeAnyShape
from code_any_shape.images import prepare_image
from code_any_shape.execute import extract_code, run_program

os.environ.setdefault("GEOFUNC_BLENDER", "/path/to/blender-5.0.1-linux-x64/blender")

img, note = prepare_image("input_rgba.png")
model = CodeAnyShape("Dyfcalid/code-any-shape-4b")
gen = model.generate(img, temperature=0.0, max_new_tokens=4608)
if gen.finish == "length":
    gen = model.generate(img, temperature=0.6, top_p=0.95, max_new_tokens=4608)

code = extract_code(gen.text)
assert code is not None, f"No valid Python extracted (finish={gen.finish})"
with open("shape.py", "w", encoding="utf-8") as f:
    f.write(code)

res = run_program(code, "shape.glb", seed_key="shape", sandbox=True, timeout=180)
assert res.get("ok"), f"Blender sandbox build failed: {res.get('error')}"
print("Built GLB:", res)
```

## Step 3: Live Parametric Editing Pattern (`~2–4 s` CPU Rebuild)

Inspect uppercase numeric constants at the top of `shape.py` (e.g., `WIDTH`, `HEIGHT`, `PANES`, `RADIUS`, `WAVE_COUNT`, `DECK_RIBS`), modify only those values, and rebuild directly via `run_program(...)` — zero LLM re-generation required:

```python
from code_any_shape.execute import run_program

code = open("skateboard.py", encoding="utf-8").read()
edited = (
    code.replace("RADIUS = .054", "RADIUS = .105")
        .replace("DECK_RIBS = 3", "DECK_RIBS = 7")
        .replace("LENGTH = 1.02", "LENGTH = 1.38")
)
res = run_program(edited, "skateboard_cruiser.glb", seed_key="skateboard_cruiser", sandbox=True)
assert res.get("ok"), res.get("error")
```

*Tip:* On polar/gear programs (`gear.py`), if raising `WAVE_COUNT` above `24`, also increase `sections` (e.g. `sections = WAVE_COUNT * 12`) to keep tooth flanks smooth. Before 3D printing `gf.assembly` outputs, verify manifold watertightness in Blender (`bmesh` / `Remesh`) or switch `gf.assembly` to `gf.union`.

## Verified Telemetry Reference (AMD Strix Halo `ROCm 10.0`)

- **Model Load:** `6.33 s` (`+8.73 GB` ΔGTT)
- **Steady Decode:** `16.8–17.3 tok/s` (`bf16`), `+9.24–9.38 GB` ΔGTT normal / `+11.17 GB` at `12K` tokens, `0 B` swap, `0.000 GB` post-exit leak
- **Canonical + Hard-Surface Suite:** `5/5` canonical CAD (`10.2–51.0 s`, `19.4–598.9 KB`), `6-DOF Robot Arm` PASS (`221.6 s`, `135` lines, `37,096` tris, `1.14 MB`), `Forklift Photo` (`205.8 s`, `129` lines → 60s Python repair unlocks `CARRIAGE_Z` lift in `4.02 s`), `Forklift Clay` (`t=0.6` loop escape in `236.7 s`, `14,768` tris vs. `Direct3D-V3 1.1` `6.64M` tris in `14m 38s`, `+11.91 GB` ΔGTT, `0.000 GB` leak)
- **Live Parametric Edits:** `6/6` PASS (`4.02–5.06 s` busy / `~2.04 s` idle)
- **Licenses:** `Dyfcalid/code-any-shape-4b`, `code-any-shape`, `geofunc 1.0.1` = **Apache-2.0**; optional `geofunc-extra-objects` = **GPL-2.0-or-later**.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-09-code-any-shape-4b · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-09-code-any-shape-4b/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
