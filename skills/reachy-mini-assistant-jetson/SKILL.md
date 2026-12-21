---
name: reachy-mini-assistant-jetson
description: "Lab-verified JetPack 6.2.3 bring-up, CTranslate2 v4.8.1 CUDA build, 0-swap 8 GB co-residency guardrails, Kokoro CPU IPC fix, and measured latency/power telemetry for NVIDIA-AI-IOT/reachy-mini-jetson-assistant on Jetson Orin Nano Super 8 GB."
metadata:
  author: robotikamagazine
  issue: "053"
  license: "Apache-2.0 (core + Cosmos-Reason2-2B OpenMDW + faster-whisper/Silero/YuNet MIT) + GPL-3.0 subprocess (kokoro-onnx -> phonemizer-fork + espeak-ng)"
  repo: "https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant"
  verified_bench: "Jetson Orin Nano Super 8 GB (JetPack 6.2.3 L4T R36.5.2, CUDA 12.6, Python 3.10.12, 0 MiB swap)"
  score: "8.2/10"
---

# Reachy Mini Jetson Assistant on Jetson Orin Nano Super (JetPack 6.2.3) — Verified Playbook

Bench-verified on an **8 GB NVIDIA Jetson Orin Nano Super** running **JetPack 6.2.3** (`L4T R36.5.2`, `CUDA 12.6`, `Python 3.10.12`, `0 MiB` swap) in software-only mode (`reachy.enabled: false`, zero USB robot attached). The default `scripts/setup_jetson.sh` targets **JetPack 7.2 / Python 3.12 / CUDA 13.2** and hard-fails on JetPack 6.2.3; following `SETUP.md` (`config/settings.jp6.yaml`) plus compiling `CTranslate2 v4.8.1` with CUDA (`-j3`) unlocks **`0.37–0.64 s` STT**, **`1.32 s` median VLM**, and **`1.80–2.24 s` First-Audio E2E** at **`6.49 W` avg `VDD_IN`**.

## Verified Bench Telemetry (2026-12-21, Jetson Orin Nano Super, 0 Swap)

| Component / Config | Hardware / Precision | Cold Load | Warm Latency | RAM Delta / Free (`7.43 GiB` total) | Notes |
| --- | --- | :---: | :---: | :---: | --- |
| **Silero VAD** (`v6` ONNX) | CPU (`512` samples / `32 ms`) | — | **`0.308 ms/chunk`** (`49.29 ms / 160`) | `-70 MB` | `max=0.9961`, `mean=0.9516`, `silence=0.0538` |
| **YuNet Face Detector** | OpenCV `5.1.0` CPU (`640px` scale) | `0.698 s` | **`20.23 ms`** (`1024×1344`) / **`9.47 ms`** (`1600×900`) | negligible | Zero FPs on chrome neck or 5 bystanders |
| **`faster-whisper` (`small.en`)** | PyPI `ctranslate2 4.9.4` CPU `int8` | `8.07 s` | `3.662 s` (`5.12 s` WAV) | — | Default `pip` wheel has `cuda_devices: 0` |
| **`faster-whisper` (`small.en`)** | Built `CT2 v4.8.1` **CUDA `int8` / `fp16`** | `1.45 s` / `0.66 s` | **`0.643 s`** (`5.70×`) / **`0.580 s`** (`6.31×`) | `0.17 GiB` left co-res → **OOM!** | Triggers Linux `SIGKILL` on `llama-server` w/ Kokoro CUDA |
| **`faster-whisper` (`base.en`)** | CPU `int8` vs **CUDA `int8` / `fp16`** | `3.52 s` / `0.69 s` | `1.307 s` vs **`0.370 s`** (`3.53×`) / **`0.331 s`** | `~320 MB` delta | 100% verbatim transcript; fits 0-swap co-resident |
| **`faster-whisper` (`tiny.en`)** | CPU `int8` vs **CUDA `int8` / `fp16`** | `3.47 s` / `1.04 s` | `0.736 s` vs **`0.352 s`** / **`0.192 s`** | smaller | Lowercase/punctuation drift (`Robot,`) |
| **Kokoro ONNX TTS** (`338 MB`) | `onnxruntime-gpu 1.24.0` **CUDA** | `1.821 s` | `1.085 s` cold / **`0.499 s`** (`2.52 s` WAV) | **`-1.04 GiB`** (`2.00 → 0.96 GiB`) | `5.05×` real-time; heavy CUDA context cost |
| **Kokoro ONNX TTS** (`338 MB`) | `CPUExecutionProvider` | `1.59 s` | `1.981 s` / **`2.051 s`** (`2.52 s` WAV) | **`-471.1 MB`** (`-590 MB` saved) | `1.23×` real-time; safe `0.74 GiB` 0-swap headroom |
| **VLM (`Cosmos-Reason2-2B-Q4_K_M`)** | `llama-server` `b13171` CUDA (`MAXN_SUPER`) | `4.16 s` | TTFT **`1.130 s`** / tot **`1.321 s`** (`0.55–1.94 s`) | **`2.07 GiB` free** (`5.35/7.43 GiB`) | `538–602 tok/s` prompt, `43.3–45.2 tok/s` decode |
| **VLM (`15W` mode, `nvpmodel -m 0`)** | `llama-server` `b13171` CUDA (`15W`) | — | TTFT `0.168–0.715 s` / tot **`0.476–1.029 s`** | `2.07 GiB` free | **`10.11 W` avg** (`11.78 W` max `VDD_IN`) |
| **E2E (`base.en` CUDA + Kokoro CUDA)** | `MAXN_SUPER`, `0 B` swap (`3` turns) | — | **First-Audio `1.80–2.24 s`** · Full `3.12–3.51 s` | **`0.07 GiB` free** (`7,412/7,607 MB`) | **`6.49 W` avg / `17.29 W` max**; hits `NvMap err 12` |
| **E2E (`base.en` CUDA + Kokoro CPU)** | `MAXN_SUPER`, `0 B` swap (`2` turns) | — | **First-Audio `2.04–2.65 s`** · Full `5.45–7.10 s` | **`0.74 GiB` free** (`6.69/7.43 GiB`) | Zero `NvMap` errors, zero OOMs (`4.91–5.80 s` WAV) |

## Hard Traps & Fixes Caught on JetPack 6.2.3

1. **`./scripts/setup_jetson.sh` Hard-Fails on JetPack 6.2.3:**
   `packaging/jetson-wheels.json` only ships `jp72-l4t39.2-cu13.2-py3.12-sm87`. On JetPack 6.2.3 (`L4T 36.5.2`, `CUDA 12.6`, `Python 3.10`), `--check-only` exits `1` (`matches=0`). **Fix:** Follow `SETUP.md` and export `REACHY_ASSISTANT_CONFIG=config/settings.jp6.yaml` (or use `settings.jp72-no-reachy.yaml` base with `reachy.enabled: false`).
2. **PyPI `ctranslate2` (`4.9.4`) Has Zero CUDA Support on ARM64 (`3.662 s` vs `0.643 s`):**
   `pip install -r requirements.txt` installs CPU-only `ctranslate2` (`cuda_devices: 0`). **Fix:** Build `OpenNMT/CTranslate2` `v4.8.1` with `-DWITH_CUDA=ON -DWITH_CUDNN=ON -DCUDA_ARCH_LIST="8.7" -DOPENMP_RUNTIME=NONE -DWITH_MKL=OFF` using **`make -j3`** (never `-j$(nproc)` on 0-swap 8 GB Jetsons) into a sandbox `--prefix`, set `CTRANSLATE2_ROOT` + `LD_LIBRARY_PATH`, and `pip install --no-build-isolation .` from `CTranslate2/python` (remember to `cd` out of `CTranslate2/python` before importing `ctranslate2`!).
3. **`numpy==1.26.4` vs `reachy-mini==1.3.1` / `onnxruntime-gpu` Metadata Clash:**
   Install `onnxruntime-gpu==1.24.0` from `https://pypi.jetson-ai-lab.io/jp6/cu126`, install `reachy-mini==1.3.1`, then re-pin `numpy==1.26.4` per `SETUP.md`. `pip check` reports metadata conflicts (`reachy-mini` wants `numpy>=2.2.5`; `kokoro-onnx`/`opencv` want `numpy>=2` and `onnxruntime`), **but** all `47` unit tests (`pytest -v`, `1` JP7.2 wheel test skipped) and live CUDA inference pass cleanly.
4. **0-Swap 8 GB Co-Residency OOM Wall (`small.en` Kills `llama-server`):**
   `Cosmos-Reason2-2B-Q4_K_M` (`1.28 GB`) + `mmproj-F16` (`0.82 GB`) + `Kokoro CUDA` (`-1.04 GiB`) + `small.en CUDA` leaves `0.17 GiB` (`7.26/7.43 GiB`) and Linux OOM-killer **`SIGKILL`s `llama-server`** (`2.92 GiB` anon RSS) during STT/TTS warmup (`[Errno 111] Connection refused`). `base.en CUDA` + `Kokoro CUDA` completes 3 turns (`1.80–2.24 s` First-Audio) **but** drops to `0.07 GiB` free (`7,412/7,607 MB`) with `NvMapMemAllocInternalTagged: 1075072515 error 12`. **Fix:** Either add **8 GB NVMe swap** per `SETUP.md`, or run `base.en CUDA` + **`Kokoro CPU`** (`0.74 GiB` free, zero `NvMap` errors).
5. **`app/tts_worker.py` `EP Error` Breaks JSON IPC on CPU Fallback:**
   `app/tts_worker.py:62` sets `os.environ["ONNX_PROVIDER"] = "CUDAExecutionProvider"` whenever `CUDAExecutionProvider` appears in `ort.get_available_providers()`. Passing `CUDA_VISIBLE_DEVICES=""` to force CPU triggers ONNX Runtime to write `'*************** EP Error ***************'` to `stdout`, breaking the parent `json.loads()` handshake (`TTS worker sent invalid init response`). **Fix:** Check `REACHY_TTS_CPU=1` inside `app/tts_worker.py` and explicitly set `ONNX_PROVIDER=CPUExecutionProvider`.
6. **VLM Accuracy & Hardware Boundaries:**
   Running native `llama-server` (`b13171`) with `-ngl 999 -c 1024 -b 128 -ub 128 -np 1 -fa on --cache-reuse 256 --cache-ram 0 --reasoning off` hit `0.55–1.94 s` (`43–45 tok/s`) vs `6.3–7.4 s` in legacy Docker screenshots, but `Cosmos-Reason2-2B` missed small hair clips, undercounted 5 techs as `3`, and hallucinated a `'green circuit board'` when asked a circuit-board question over a non-board portrait. Software-only tests verified FastAPI `:8090` (`GET /` 200, `/ws` handshake), Silero, STT, VLM, TTS, and YuNet without physical Reachy Mini motor actuation.

## Sandbox Reproduction (JetPack 6.2.3, No Physical Robot Required)

```bash
mkdir -p ~/robotika-lab/reachy-mini-assistant && cd ~/robotika-lab/reachy-mini-assistant
git clone --depth 1 https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant.git repo
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip wheel setuptools && pip install -r repo/requirements.txt pytest
pip uninstall -y onnxruntime && pip install onnxruntime-gpu --extra-index-url https://pypi.jetson-ai-lab.io/jp6/cu126
pip install "reachy-mini==1.3.1" && pip install "numpy==1.26.4"

# Build CTranslate2 v4.8.1 with CUDA sm_87 (cap -j3 on 0-swap 8 GB Jetson)
pip install pybind11
git clone --depth 1 --branch v4.8.1 https://github.com/OpenNMT/CTranslate2.git CTranslate2
cd CTranslate2 && git submodule update --init --recursive && mkdir build && cd build
PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda cmake .. -DWITH_CUDA=ON -DWITH_CUDNN=ON -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH_LIST="8.7" -DOPENMP_RUNTIME=NONE -DWITH_MKL=OFF -DCMAKE_INSTALL_PREFIX="$HOME/robotika-lab/reachy-mini-assistant/local"
make -j3 && cmake --install .
LD_LIBRARY_PATH="$HOME/robotika-lab/reachy-mini-assistant/local/lib" CTRANSLATE2_ROOT="$HOME/robotika-lab/reachy-mini-assistant/local" pip install --no-build-isolation ../python
cd ~/robotika-lab/reachy-mini-assistant

# Start Cosmos-Reason2-2B VLM on :8080 and verify all 47 unit tests
wget -c -O repo/models/Cosmos-Reason2-2B-Q4_K_M.gguf https://huggingface.co/Kbenkhaled/Cosmos-Reason2-2B-GGUF/resolve/main/Cosmos-Reason2-2B-Q4_K_M.gguf
wget -c -O repo/models/mmproj-Cosmos-Reason2-2B-F16.gguf https://huggingface.co/Kbenkhaled/Cosmos-Reason2-2B-GGUF/resolve/main/mmproj-Cosmos-Reason2-2B-F16.gguf
cd repo && ../venv/bin/pytest -v
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-21-lab-reachy-mini-assistant-jetson · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-21-lab-reachy-mini-assistant-jetson/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
