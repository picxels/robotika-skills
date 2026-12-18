# Live Local Talking-Avatar Studio (Zero Cloud · ~508 MB VRAM)

Reference implementation from **Robotika Magazine Issue #038** ([full visual audit & report](https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar)).

Talk live to an open-source local AI studio host using four small local models with **$0 cloud API cost**:
- **Ears (STT):** `faster-whisper` (`base.en`, CPU `int8`, `0 MB` VRAM, ~160–225 ms) — passes `float32` NumPy arrays directly to avoid PyAV 19 file-open breaks.
- **Brain (LLM):** Any OpenAI-compatible local server (`llama-server`, Ollama, vLLM, LM Studio) streaming sentence-by-sentence.
- **Voice (TTS):** `kokoro-onnx` v1.0 (`82M` ONNX, CPU, ~300–550 ms/sentence, studio voices `af_heart`, `af_bella`, `af_sky`, `bf_emma`).
- **Face (Avatar):** `Ampixa/talkinghead` (`ampixa-talkinghead==0.1.0`, Apache-2.0, `~508 MB` VRAM on RTX 5090 — `~14 ms/f` Full SPADE / `~3–5 ms/f` TensorRT).

### What This Fixes Over Stock TalkingHead
1. **5-Line RMS VAD Silence Lock (`avatar_server.py`):** Stock TalkingHead leaves mouths hanging slightly ajar during quiet pauses. We pad `100 ms` leading silence so frame 0 is guaranteed closed-mouth rest, then gate the 6 lip keypoints `[6, 12, 14, 17, 19, 20]` whenever 40 ms audio RMS drops into silence.
2. **Zero-Black-Flash A/B Double-Buffered HTML5 Player (`index.html`):** Swapping `src` on a single `<video>` element flashes solid black between sentences. Our player stacks a static backdrop + looping `idle_blink.mp4` + two alternating speech buffers (`#vid-a`, `#vid-b`), preloading sentence `N+1` while `N` plays and swapping strictly inside `requestVideoFrameCallback`.
3. **Parallel CPU-TTS / GPU-Render Pipeline (`studio_bridge.py`):** Uses a 2-worker executor emitting strictly in sentence order so Kokoro CPU synthesis for sentence `N+1` overlaps while the GPU renders sentence `N`.
4. **Live A/B Review Knobs:** Toggle `Full SPADE` vs `Realtime TRT`, `head_motion` (`0.0` locked vs `0.5` gentle vs `1.0` shipping default), voice preset, and `VAD Silence Lock` live mid-conversation.

---

## 3-Minute Quickstart

### 1. Install dependencies in a clean Python 3.11/3.12 venv

```bash
uv venv .venv --python 3.12
# NVIDIA CUDA + TensorRT (or swap --torch-backend for your platform / ROCm / Apple Silicon)
uv pip install --python .venv/bin/python "ampixa-talkinghead[tensorrt] @ git+https://github.com/Ampixa/talkinghead.git"
uv pip install --python .venv/bin/python kokoro-onnx faster-whisper soundfile
```

### 2. Download Kokoro v1.0 voice weights (~337 MB) & place a portrait

```bash
mkdir -p models
curl -fL -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -fL -o models/voices-v1.0.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

Drop any frontal, **closed-mouth** portrait image at `./host.jpg` (or pass `HOST_IMAGE=/path/to/portrait.jpg` — even better, pass a **100%-silent, closed-mouth breathing cinema video** like an LTX-2.5 5 s loop with `head_motion=0.0` for real breathing shoulders and zero neck seam!).

### 3. Start the Avatar + TTS + STT GPU Backend (port `8811`)

```bash
HOST_IMAGE=./host.jpg MODEL_DIR=./models .venv/bin/python avatar_server.py
```

### 4. Start the Streaming Studio Console Bridge (port `8800`)

Point `LLM_BASE_URL` at any running local OpenAI-compatible server (`llama-server`, Ollama `http://127.0.0.1:11434`, LM Studio, etc.):

```bash
LLM_BASE_URL=http://127.0.0.1:8091 LLM_MODEL=qwen3.8-flash-next python studio_bridge.py
```

Open **`http://127.0.0.1:8800/`** in your browser (`127.0.0.1` is a Chromium Secure Context so microphone access works with no HTTPS cert), click **🎙 Talk** (or type a message), and talk live!

*(Split-host mode: run `avatar_server.py` on your GPU workstation and forward port `8811` over SSH with `ssh -N -L 8811:127.0.0.1:8811 user@gpu-box`, keeping the UI bridge on your laptop.)*

## License
- These example scripts and HTML console: **MIT License** (Robotika Magazine).
- Upstream models retain their own licenses: `Ampixa/talkinghead` (`Apache-2.0`), `Kokoro v1.0` (`Apache-2.0`), `faster-whisper` (`MIT`).
