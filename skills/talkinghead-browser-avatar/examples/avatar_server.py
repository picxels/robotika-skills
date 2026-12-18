#!/usr/bin/env python3
"""
Local Live Talking-Avatar Backend (Ampixa TalkingHead + Kokoro v1.0 TTS + Faster-Whisper STT).
Includes our 5-line RMS VAD silence-lock patch so mouths snap cleanly closed during pauses.

Environment variables:
  HOST_IMAGE      Path to a frontal closed-mouth portrait (.jpg/.png) or silent closed-mouth .mp4 (default: ./host.jpg)
  MODEL_DIR       Directory containing kokoro-v1.0.onnx and voices-v1.0.bin (default: ./models)
  CLIPS_DIR       Directory for generated MP4 turn clips (default: ./clips)
  LOAD_REALTIME   Set to "0" to skip loading a second realtime renderer (default: "1")
  WHISPER_MODEL   Faster-Whisper model size (default: "base.en")
  PORT            Listen port on 127.0.0.1 (default: 8811)
"""
import gc
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro

from ampixa_talkinghead import Avatar
from ampixa_talkinghead.avatar import FPS, SR, _emotion, _seed, _TorchOneStepMotion
from ampixa_talkinghead.gestures import gesture_offsets

ROOT = Path(__file__).resolve().parent
HOST_IMG = Path(os.environ.get("HOST_IMAGE", str(ROOT / "host.jpg"))).resolve()
MODELS = Path(os.environ.get("MODEL_DIR", str(ROOT / "models"))).resolve()
CLIPS = Path(os.environ.get("CLIPS_DIR", str(ROOT / "clips"))).resolve()
PORT = int(os.environ.get("PORT", "8811"))
LOAD_REALTIME = os.environ.get("LOAD_REALTIME", "1") != "0"
WHISPER_SIZE = os.environ.get("WHISPER_MODEL", "base.en")

CLIPS.mkdir(parents=True, exist_ok=True)
IDLE_MP4 = CLIPS / "idle_blink.mp4"

GPU_LOCK = threading.Lock()
STT_LOCK = threading.Lock()
TTS_LOCK = threading.Lock()

# The 6 active lip keypoints in TalkingHead's 21-keypoint LivePortrait motion space
LIP_KP = [6, 12, 14, 17, 19, 20]

print(f"[BOOT] Loading Kokoro v1.0 ONNX TTS from {MODELS}...", flush=True)
kokoro = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))

print(f"[BOOT] Loading faster-whisper ({WHISPER_SIZE}, CPU int8, 0 VRAM)...", flush=True)
whisper_model = WhisperModel(
    WHISPER_SIZE,
    device="cpu",
    compute_type="int8",
    download_root=str(MODELS / "whisper"),
)

print(f"[BOOT] Loading TalkingHead Full SPADE for {HOST_IMG}...", flush=True)
t0 = time.perf_counter()
av_full = Avatar(str(HOST_IMG), renderer="full", network_backend="onnx")
print(f"[BOOT] Full SPADE ready in {time.perf_counter() - t0:.2f}s", flush=True)

av_rt = None
if LOAD_REALTIME:
    print("[BOOT] Loading TalkingHead Realtime renderer...", flush=True)
    t1 = time.perf_counter()
    av_rt = Avatar(str(HOST_IMG), renderer="realtime", network_backend="onnx")
    print(f"[BOOT] Realtime ready in {time.perf_counter() - t1:.2f}s", flush=True)

# Pre-render seamless 4.0s blinking idle loop (for still portraits) and warm renderers
if av_full.info.get("is_image_flag", True):
    print("[BOOT] Rendering 4.0s idle blink loop...", flush=True)
    av_full.blink(str(IDLE_MP4), duration=4.0, seed=7)
else:
    # For a silent closed-mouth source video, copy it directly as the idle loop
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(HOST_IMG), "-an", "-c:v", "copy", str(IDLE_MP4)])

warm_wav = CLIPS / "_warm.wav"
samples, sr = kokoro.create("Ready.", voice="af_heart", speed=1.02, lang="en-us")
sf.write(str(warm_wav), samples, sr)
av_full.speak(str(warm_wav), str(CLIPS / "_warm_full.mp4"), emotion=None, head_motion=0.0, seed=1)
if av_rt is not None:
    av_rt.speak(str(warm_wav), str(CLIPS / "_warm_rt.mp4"), emotion=None, head_motion=0.0, seed=1)
for tmp in (warm_wav, CLIPS / "_warm_full.mp4", CLIPS / "_warm_rt.mp4"):
    try:
        tmp.unlink()
    except OSError:
        pass
print(
    f"[BOOT] Warmup done! full={av_full.backend} ({av_full.last_stats.get('ms_per_frame')} ms/f)"
    + (f" | rt={av_rt.backend} ({av_rt.last_stats.get('ms_per_frame')} ms/f)" if av_rt else ""),
    flush=True,
)


def compute_vad_envelope(wav: np.ndarray, n_frames: int) -> np.ndarray:
    """5-line RMS speech gate [0..1] that closes lingering open lips during silent pauses."""
    hop = SR // FPS  # 640 samples per 25fps frame
    rms = np.array(
        [float(np.sqrt(np.mean(wav[i * hop : (i + 1) * hop] ** 2))) if i * hop < len(wav) else 0.0 for i in range(n_frames)],
        dtype=np.float32,
    )
    rms_sm = np.convolve(rms, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    return np.clip((rms_sm - 0.008) / 0.018, 0.0, 1.0)


def speak_with_vad(
    av: Avatar,
    audio_path: Path,
    out_path: Path,
    head_motion: float = 0.0,
    vad_lock: bool = True,
    smo_k_d: int = 1,
    seed: int = 1,
):
    """Run TalkingHead speak() with optional VAD silence-lock & custom smoothing."""
    orig_smo = av.kw.get("smo_k_d", 3)
    av.kw["smo_k_d"] = int(smo_k_d) if vad_lock else 3
    try:
        t0 = time.perf_counter()
        wav, _ = librosa.load(str(audio_path), sr=SR)
        if len(wav) == 0:
            raise ValueError("Empty audio")
        n = math.ceil(len(wav) / SR * FPS)
        feat = av._audio_features(wav, n)
        _seed(seed)
        noise_rng = np.random.default_rng(seed)
        av._noise = lambda: noise_rng.standard_normal((1, 80, 265), dtype=np.float32)
        if av._motion is None:
            if av.network_backend == "onnx":
                from ampixa_talkinghead.onnx_runtime import OneStepMotion

                av._motion = OneStepMotion(av._onnx_networks(), lambda: av._noise())
            else:
                av._motion = _TorchOneStepMotion(lambda: av._noise())
        motion = av._motion_seq(feat, _emotion(None, av.kw["emo"]))

        if vad_lock and len(motion) > 0:
            alpha = compute_vad_envelope(wav, len(motion))
            # Leading 100ms silence pad guarantees frame 0 is true closed-mouth rest
            rest_exp = motion[0]["exp"].reshape(21, 3).copy()
            for i in range(len(motion)):
                a = float(alpha[i])
                if a < 0.999:
                    exp = motion[i]["exp"].reshape(21, 3).copy()
                    for kp in LIP_KP:
                        exp[kp] = rest_exp[kp] * (1.0 - a) + exp[kp] * a
                    motion[i]["exp"] = exp.reshape(motion[i]["exp"].shape)

        t1 = time.perf_counter()
        gest = gesture_offsets([], len(motion))
        ms = av._speech_stitch(n, float(head_motion))

        def keypoints(i, src):
            return ms(av.info["x_s_info_lst"][src], motion[i], **gest[i])

        stats = av._render_video(len(motion), keypoints, out_path, str(audio_path))
        av.last_stats = {"frames": n, "audio_motion_s": round(t1 - t0, 3), **stats, "backend": av.backend}
        return av.last_stats
    finally:
        av.kw["smo_k_d"] = orig_smo


def prune_clips(keep: int = 32):
    mp4s = sorted(CLIPS.glob("turn_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in mp4s[keep:]:
        try:
            old.unlink()
        except OSError:
            pass


def synthesize_tts(text: str, voice: str = "af_heart", speed: float = 1.02) -> tuple[Path, float, float]:
    t0 = time.perf_counter()
    clean = re.sub(r"[*_`#\[\]()]+", " ", text).strip() or "Hmm."
    with TTS_LOCK:
        samples, sr = kokoro.create(clean, voice=voice, speed=speed, lang="en-us")
    # 100ms leading silence guarantees closed-mouth frame 0 for VAD; 180ms tail closes lips cleanly
    wav = np.concatenate(
        [np.zeros(int(sr * 0.10), dtype=np.float32), samples.astype(np.float32), np.zeros(int(sr * 0.18), dtype=np.float32)]
    )
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 1e-4:
        wav = wav * min(1.0, 0.85 / peak)
    wav_path = CLIPS / f"tmp_{uuid.uuid4().hex[:10]}.wav"
    sf.write(str(wav_path), wav, sr)
    return wav_path, (time.perf_counter() - t0) * 1000.0, len(wav) / sr


def transcribe_audio(raw_bytes: bytes, mime: str = "audio/webm") -> tuple[str, float]:
    """Decode to 16kHz float32 NumPy array so faster-whisper bypasses PyAV 19 av.open() bugs."""
    t0 = time.perf_counter()
    ext = ".wav" if "wav" in mime else (".ogg" if "ogg" in mime else ".webm")
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / f"in{ext}"
        wav_p = Path(td) / "in16k.wav"
        in_p.write_bytes(raw_bytes)
        if ext == ".wav":
            audio_np, sr_in = sf.read(str(in_p), dtype="float32")
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=1)
            if sr_in != 16000:
                audio_np = librosa.resample(audio_np, orig_sr=sr_in, target_sr=16000)
        else:
            subprocess.check_call(
                ["ffmpeg", "-y", "-v", "error", "-i", str(in_p), "-ar", "16000", "-ac", "1", str(wav_p)],
                timeout=20,
            )
            audio_np, _ = sf.read(str(wav_p), dtype="float32")
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=1)
        audio_np = np.ascontiguousarray(audio_np, dtype=np.float32)
        with STT_LOCK:
            segs, _ = whisper_model.transcribe(audio_np, beam_size=1, vad_filter=False, language="en")
            text = " ".join(s.text.strip() for s in segs).strip()
    return text, (time.perf_counter() - t0) * 1000.0


def serve_mp4(handler: BaseHTTPRequestHandler, path: Path):
    if not path.is_file():
        return handler.send_error(404)
    fsize = path.stat().st_size
    rng = handler.headers.get("Range")
    if rng:
        m = re.match(r"bytes=(\d+)-(\d*)", rng)
        if m:
            start = int(m.group(1))
            end = min(int(m.group(2)) if m.group(2) else fsize - 1, fsize - 1)
            length = end - start + 1
            handler.send_response(206)
            handler.send_header("Content-Type", "video/mp4")
            handler.send_header("Accept-Ranges", "bytes")
            handler.send_header("Content-Range", f"bytes {start}-{end}/{fsize}")
            handler.send_header("Content-Length", str(length))
            handler.send_header("Cache-Control", "no-store")
            handler.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(65536, rem))
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    rem -= len(chunk)
            return
    handler.send_response(200)
    handler.send_header("Content-Type", "video/mp4")
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(fsize))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            handler.wfile.write(chunk)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/health":
            mem_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0
            return self._json(
                200,
                {
                    "ok": True,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "vram_alloc_mb": mem_mb,
                    "backends": {"full": av_full.backend, "realtime": av_rt.backend if av_rt else "disabled"},
                    "idle_ready": IDLE_MP4.exists(),
                },
            )
        if p == "/idle.mp4":
            return serve_mp4(self, IDLE_MP4)
        if p == "/host.jpg":
            data = HOST_IMG.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if p.startswith("/clips/"):
            name = Path(p).name
            if not re.match(r"^[A-Za-z0-9_.-]+\.mp4$", name):
                return self.send_error(400)
            return serve_mp4(self, CLIPS / name)
        self.send_error(404)

    def do_POST(self):
        p = self.path.split("?")[0]
        cl = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(cl) if cl > 0 else b""
        if p == "/stt":
            try:
                text, stt_ms = transcribe_audio(body, self.headers.get("Content-Type", "audio/webm"))
                return self._json(200, {"text": text, "stt_ms": round(stt_ms, 1)})
            except Exception as e:
                return self._json(500, {"error": str(e)})
        if p == "/speak":
            try:
                req = json.loads(body.decode("utf-8"))
                text = str(req.get("text", "")).strip()
                renderer = req.get("renderer", "full")
                head_motion = float(req.get("head_motion", 0.0))
                vad_lock = bool(req.get("vad_lock", True))
                voice = str(req.get("voice", "af_heart"))
                seed = int(req.get("seed", int(time.time() * 100) % 10000))

                wav_path, tts_ms, dur_s = synthesize_tts(text, voice=voice)
                clip_name = f"turn_{uuid.uuid4().hex[:10]}.mp4"
                out_mp4 = CLIPS / clip_name
                av = av_rt if (renderer == "realtime" and av_rt is not None) else av_full

                t_av = time.perf_counter()
                with GPU_LOCK:
                    stats = speak_with_vad(
                        av, wav_path, out_mp4, head_motion=head_motion, vad_lock=vad_lock, smo_k_d=1 if vad_lock else 3, seed=seed
                    )
                av_ms = (time.perf_counter() - t_av) * 1000.0
                try:
                    wav_path.unlink()
                except OSError:
                    pass
                prune_clips()
                return self._json(
                    200,
                    {
                        "clip_url": f"/clips/{clip_name}",
                        "text": text,
                        "renderer": renderer,
                        "backend": stats.get("backend"),
                        "head_motion": head_motion,
                        "vad_lock": vad_lock,
                        "tts_ms": round(tts_ms, 1),
                        "avatar_ms": round(av_ms, 1),
                        "render_s": round(float(stats.get("render_s", 0)), 3),
                        "ms_per_frame": round(float(stats.get("ms_per_frame", 0)), 1),
                        "frames": int(stats.get("frames", 0)),
                        "duration_s": round(dur_s, 2),
                    },
                )
            except Exception as e:
                return self._json(500, {"error": str(e)})
        self.send_error(404)


def cleanup(*_):
    global av_full, av_rt
    try:
        del av_full, av_rt
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cleanup)
    signal.signal(signal.SIGINT, cleanup)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[READY] Live Avatar GPU Backend listening on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()
