#!/usr/bin/env python3
"""
Streaming Studio Console Bridge (SSE sentence-relay + parallel TTS/GPU pipeline).
Connects index.html to any OpenAI-compatible local LLM + avatar_server.py.

Environment variables:
  AVATAR_URL      URL of avatar_server.py (default: http://127.0.0.1:8811)
  LLM_BASE_URL    OpenAI-compatible LLM server (default: http://127.0.0.1:8091)
  LLM_MODEL       Model alias passed to /v1/chat/completions (default: qwen3.8-flash-next)
  PORT            Local console port (default: 8800)
"""
import concurrent.futures
import json
import os
import re
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AVATAR_URL = os.environ.get("AVATAR_URL", "http://127.0.0.1:8811").rstrip("/")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8091").rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.8-flash-next")
PORT = int(os.environ.get("PORT", "8800"))

SYSTEM_PROMPT = os.environ.get(
    "AVATAR_SYSTEM_PROMPT",
    "You are Vera, a sharp, warm, witty live studio host running locally on an open-source talking avatar stack. "
    "Reply like a natural spoken co-host in 2 or 3 short sentences max (under 45 words total). "
    "Never use markdown, bullet lists, emojis, or stage directions — only clean spoken English.",
)


def split_sentences(buf: str):
    """Pop complete sentences from a streaming token buffer."""
    out = []
    while True:
        m = re.search(r"([.!?]+)\s+", buf)
        if not m:
            break
        end = m.end()
        cand = buf[:end].strip()
        if len(cand) < 28:
            m2 = re.search(r"([.!?]+)\s+", buf[end:])
            if not m2:
                break
            end = end + m2.end()
            cand = buf[:end].strip()
        out.append(cand)
        buf = buf[end:]
    return out, buf


def clean_spoken(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    s = re.sub(r"[*_`#]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def avatar_speak(text: str, opts: dict) -> dict:
    payload = json.dumps(
        {
            "text": text,
            "renderer": opts.get("renderer", "full"),
            "head_motion": float(opts.get("head_motion", 0.0)),
            "vad_lock": bool(opts.get("vad_lock", True)),
            "voice": opts.get("voice", "af_heart"),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{AVATAR_URL}/speak",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_llm(messages: list):
    payload = json.dumps(
        {
            "model": LLM_MODEL,
            "messages": messages,
            "stream": True,
            "temperature": 0.7,
            "max_tokens": 140,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{LLM_BASE_URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                tok = json.loads(data)["choices"][0].get("delta", {}).get("content")
                if tok:
                    yield tok
            except Exception:
                continue


def proxy_avatar_get(handler: BaseHTTPRequestHandler, subpath: str):
    headers = {"Range": handler.headers["Range"]} if "Range" in handler.headers else {}
    req = urllib.request.Request(f"{AVATAR_URL}{subpath}", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            handler.send_response(resp.status)
            for h in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges", "Cache-Control"):
                v = resp.headers.get(h)
                if v is not None:
                    handler.send_header(h, v)
            handler.end_headers()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                handler.wfile.write(chunk)
    except urllib.error.HTTPError as e:
        handler.send_error(e.code, str(e))
    except Exception as e:
        handler.send_error(502, str(e))


class BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, event: str, data: dict):
        self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            body = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if p == "/api/health":
            avatar_ok, llm_ok = {}, False
            try:
                with urllib.request.urlopen(f"{AVATAR_URL}/health", timeout=4) as r:
                    avatar_ok = json.loads(r.read().decode("utf-8"))
            except Exception as e:
                avatar_ok = {"ok": False, "error": str(e)}
            try:
                with urllib.request.urlopen(f"{LLM_BASE_URL}/health", timeout=3) as r:
                    llm_ok = r.status == 200
            except Exception:
                try:
                    with urllib.request.urlopen(f"{LLM_BASE_URL}/v1/models", timeout=3) as r:
                        llm_ok = r.status == 200
                except Exception:
                    llm_ok = False
            return self._send_json(200, {"avatar": avatar_ok, "llm_ok": llm_ok})
        if p.startswith("/avatar/"):
            return proxy_avatar_get(self, p[len("/avatar") :])
        self.send_error(404)

    def do_POST(self):
        p = self.path.split("?")[0]
        cl = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(cl) if cl > 0 else b""

        if p == "/api/stt":
            mime = self.headers.get("Content-Type", "audio/webm")
            req = urllib.request.Request(f"{AVATAR_URL}/stt", data=body, headers={"Content-Type": mime}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return self._send_json(200, json.loads(r.read().decode("utf-8")))
            except Exception as e:
                return self._send_json(502, {"error": str(e)})

        if p == "/api/chat":
            try:
                req_obj = json.loads(body.decode("utf-8"))
                user_msg = str(req_obj.get("message", "")).strip()
                history = req_obj.get("history", [])[-8:]
                opts = {
                    "renderer": req_obj.get("renderer", "full"),
                    "head_motion": float(req_obj.get("head_motion", 0.0)),
                    "vad_lock": bool(req_obj.get("vad_lock", True)),
                    "voice": req_obj.get("voice", "af_heart"),
                }
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()

                t_start = time.perf_counter()
                self._sse("status", {"stage": "thinking"})
                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                for h in history:
                    if h.get("role") in ("user", "assistant") and h.get("content"):
                        messages.append({"role": h["role"], "content": str(h["content"])})
                messages.append({"role": "user", "content": user_msg})

                # 2-worker ordered executor overlaps CPU Kokoro TTS for sentence N+1 while GPU renders N
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
                pending, sent_idx, full_text, buf, in_think, first_sent_ms = [], 0, "", "", False, None

                def emit_ready(block_all=False):
                    while pending and (block_all or pending[0][1].done()):
                        idx, fut, llm_ms_s = pending.pop(0)
                        try:
                            res = fut.result()
                            res["idx"] = idx
                            res["clip_url"] = "/avatar" + res["clip_url"]
                            res["llm_ms"] = round(llm_ms_s, 1)
                            res["ttfs_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
                            self._sse("clip", res)
                        except Exception as exc:
                            self._sse("error", {"error": str(exc)})

                for tok in stream_llm(messages):
                    if "<think>" in tok:
                        in_think = True
                        tok = tok.split("<think>")[0]
                    if in_think:
                        if "</think>" in tok:
                            in_think = False
                            tok = tok.split("</think>", 1)[1]
                        else:
                            continue
                    if not tok:
                        continue
                    full_text += tok
                    buf += tok
                    self._sse("token", {"delta": tok})

                    sents, buf = split_sentences(buf)
                    for s in sents:
                        sc = clean_spoken(s)
                        if not sc:
                            continue
                        llm_ms_now = (time.perf_counter() - t_start) * 1000.0
                        if first_sent_ms is None:
                            first_sent_ms = llm_ms_now
                            self._sse("status", {"stage": "rendering", "llm_first_ms": round(first_sent_ms, 1)})
                        pending.append((sent_idx, pool.submit(avatar_speak, sc, opts), llm_ms_now))
                        sent_idx += 1
                    emit_ready(block_all=False)

                rem = clean_spoken(buf)
                if rem:
                    llm_ms_now = (time.perf_counter() - t_start) * 1000.0
                    if first_sent_ms is None:
                        first_sent_ms = llm_ms_now
                        self._sse("status", {"stage": "rendering", "llm_first_ms": round(first_sent_ms, 1)})
                    pending.append((sent_idx, pool.submit(avatar_speak, rem, opts), llm_ms_now))
                    sent_idx += 1

                emit_ready(block_all=True)
                pool.shutdown(wait=False)
                self._sse(
                    "done",
                    {
                        "reply": clean_spoken(full_text),
                        "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                        "clips": sent_idx,
                    },
                )
            except Exception as e:
                try:
                    self._sse("error", {"error": str(e)})
                except Exception:
                    pass
            return
        self.send_error(404)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), BridgeHandler)
    print(f"Live Avatar Studio Console listening on http://127.0.0.1:{PORT}/", flush=True)
    srv.serve_forever()
