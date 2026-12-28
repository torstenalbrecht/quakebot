"""The slow layer: an LLM looks at a text summary every few seconds and picks
the next goal from a numbered list (so it can't invent coordinates).
Runs in a background thread — the reflex layer never waits for it.

Backends: ollama (local), anthropic, openai-compatible, heuristic (no LLM).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request

SYSTEM_PROMPT = """Du bist der Taktik-Kopf eines Quake-1-Bots. Ein schneller Reflex-Controller
übernimmt Zielen, Schießen und Laufen. Du entscheidest nur, WAS als Nächstes
getan wird. Antworte ausschließlich mit JSON:
{"ziel": "<id aus der Liste>", "aggression": <0.0-1.0>, "grund": "<max 12 Wörter>", "chat": "<optional, kurzer Spruch oder leer>"}
Faustregeln: Wenig Gesundheit -> Health/Rüstung holen und Aggression senken.
Gute Waffe fehlt -> Waffe holen. Deathmatch: Frags zählen, Powerups kontrollieren.
Story: Monster beseitigen, Schalter drücken, Schlüssel finden, dann zum Levelausgang."""


class Backend:
    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class OllamaBackend(Backend):
    def __init__(self, model: str = "qwen2.5:7b", url: str | None = None):
        self.model = model
        self.url = (url or os.environ.get("OLLAMA_URL", "http://localhost:11434")).rstrip("/")

    def complete(self, system, user):
        body = {"model": self.model, "stream": False, "format": "json",
                "options": {"temperature": 0.4, "num_predict": 120},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        return _post(f"{self.url}/api/chat", body)["message"]["content"]


class AnthropicBackend(Backend):
    def __init__(self, model: str = "claude-haiku-5-5"):
        self.model = model
        self.key = os.environ["ANTHROPIC_API_KEY"]

    def complete(self, system, user):
        body = {"model": self.model, "max_tokens": 150, "system": system,
                "messages": [{"role": "user", "content": user}]}
        res = _post("https://api.anthropic.com/v1/messages", body,
                    {"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in res["content"])


class OpenAIBackend(Backend):
    """Any OpenAI-compatible endpoint (llama.cpp server, vLLM, LM Studio ...)."""

    def __init__(self, model: str, url: str | None = None):
        self.model = model
        self.url = (url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1")).rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "none")

    def complete(self, system, user):
        body = {"model": self.model, "temperature": 0.4, "max_tokens": 150,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        res = _post(f"{self.url}/chat/completions", body, {"Authorization": f"Bearer {self.key}"})
        return res["choices"][0]["message"]["content"]


def _post(url, body, headers=None, timeout=20):
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"LLM address must start with http:// or https://: {url}")
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **(headers or {})})
    # nosemgrep: dynamic-urllib-use-detected -- only http(s), checked above
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def make_backend(spec: str) -> Backend | None:
    """'ollama:qwen2.5:7b', 'anthropic:claude-haiku-5-5', 'openai:modelname', 'none'."""
    if spec in ("", "none", "heuristic"):
        return None
    kind, _, model = spec.partition(":")
    if kind == "ollama":
        return OllamaBackend(model or "qwen2.5:7b")
    if kind == "anthropic":
        return AnthropicBackend(model or "claude-haiku-5-5")
    if kind == "openai":
        return OpenAIBackend(model)
    raise ValueError(f"Unknown LLM backend: {spec}")


class Strategist:
    """Holds the current decision; refreshes it in the background."""

    def __init__(self, backend: Backend | None, interval: float = 3.0, log=print):
        self.backend = backend
        self.interval = interval
        self.log = log
        self.decision: dict = {}
        self.decided_at = 0.0
        self._busy = False
        self._lock = threading.Lock()
        self.chat_queue: list[str] = []
        self.calls = self.failures = 0
        self.last_latency = 0.0

    def maybe_think(self, summary: str, goal_ids: set[str], urgent: bool = False):
        if self.backend is None or self._busy:
            return
        if not urgent and time.monotonic() - self.decided_at < self.interval:
            return
        self._busy = True
        threading.Thread(target=self._think, args=(summary, goal_ids), daemon=True).start()

    def _think(self, summary, goal_ids):
        t0 = time.monotonic()
        try:
            raw = self.backend.complete(SYSTEM_PROMPT, summary)
            data = parse_json(raw)
            if data.get("ziel") not in goal_ids:
                data["ziel"] = None
            with self._lock:
                self.decision = data
            if data.get("chat"):
                self.chat_queue.append(str(data["chat"])[:80])
            self.calls += 1
            self.log(f"[LLM {time.monotonic() - t0:.1f}s] {data.get('ziel')} – {data.get('grund', '')}")
        except Exception as e:  # network, parse ... keep playing on heuristics
            self.failures += 1
            self.log(f"[LLM-Fehler] {e}")
        finally:
            self.last_latency = time.monotonic() - t0
            self.decided_at = time.monotonic()
            self._busy = False

    def current(self) -> dict:
        with self._lock:
            # decisions go stale: after 3 intervals fall back to heuristics
            if time.monotonic() - self.decided_at > self.interval * 3:
                return {}
            return dict(self.decision)


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"not JSON: {text[:80]!r}")
    return json.loads(m.group(0))
