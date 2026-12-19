"""The task model behind every pipeline module: one chat completion constrained to a schema.

Prompt optimization calls the model many times from many threads, so the GPU backend is a
vLLM OpenAI-compatible server (it batches concurrent requests) and not the in-process
generator the fixed-prompt variants use. The generation settings are the same: greedy,
thinking off, llguidance grammar from a JSON Schema, compact JSON.

Every client counts its calls, tokens and seconds (``usage``), and remembers completions:
decoding is greedy, so the same request gives the same output and is never sent twice. With
``cache_path`` the memory survives a restart.

The pipeline modules reach the client through ``configure``/``current``, a process-wide
setting, because GEPA deep-copies the program for every candidate.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    finish_reason: str  # "stop", "length", or "error" when the server gave no output


class Client:
    """Caching and accounting; subclasses implement ``_complete``."""

    def __init__(self, cache_path: str | Path | None = None):
        self._lock = threading.Lock()
        self._cache: dict[str, Completion] = {}
        self._cache_file = None
        self.usage = {"calls": 0, "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "seconds": 0.0}  # fmt: skip
        if cache_path is not None:
            path = Path(cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                for line in open(path):
                    row = json.loads(line)
                    self._cache[row["key"]] = Completion(**row["completion"])
            self._cache_file = open(path, "a")

    def _complete(self, messages: list[dict[str, str]], schema: dict | None,
                  max_tokens: int) -> Completion:  # fmt: skip
        raise NotImplementedError

    def identity(self) -> str:
        """What a cached completion depends on besides the request."""
        return type(self).__name__

    def complete(self, messages: list[dict[str, str]], schema: dict | None,
                 max_tokens: int) -> Completion:  # fmt: skip
        request = json.dumps([self.identity(), messages, schema, max_tokens], sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self.usage["cached_calls"] += 1
                return hit
        done = self._complete(messages, schema, max_tokens)
        if done.finish_reason == "error":
            return done  # not remembered: a server failure is not the model's answer
        with self._lock:
            self._cache[key] = done
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += done.prompt_tokens
            self.usage["completion_tokens"] += done.completion_tokens
            self.usage["seconds"] += done.seconds
            if self._cache_file is not None:
                self._cache_file.write(json.dumps({"key": key, "completion": done.__dict__}) + "\n")
                self._cache_file.flush()
        return done


def compact(schema: dict) -> dict:
    """``schema`` with the llguidance options that make the output compact JSON."""
    return schema | {"x-guidance": {"whitespace_flexible": False, "item_separator": ",",
                                    "key_separator": ":"}}  # fmt: skip


class VLLMServerClient(Client):
    """A vLLM OpenAI-compatible server. ``model`` is the served model name: the base model,
    or the name a LoRA adapter was registered under."""

    def __init__(self, base_url: str, model: str, seed: int = 0, timeout: float = 1800,
                 cache_path: str | Path | None = None):  # fmt: skip
        super().__init__(cache_path)
        import requests

        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.seed, self.timeout = model, seed, timeout
        self._session = requests.Session()

    def identity(self) -> str:
        return f"vllm:{self.model}:{self.seed}"

    def _complete(self, messages, schema, max_tokens):
        body = {"model": self.model, "messages": messages, "temperature": 0.0, "seed": self.seed,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
        if schema is not None:
            body["structured_outputs"] = {"json": compact(schema), "disable_any_whitespace": True}
        start = time.perf_counter()
        response = self._session.post(self.url, json=body, timeout=self.timeout)
        if response.status_code == 500:
            # The server ends a request whose sampled token its grammar rejects. Decoding is
            # greedy, so asking again fails the same way: the request has no output.
            response = self._session.post(self.url, json=body, timeout=self.timeout)
            if response.status_code == 500:
                print(f"vLLM server 500 twice, no output: {response.text[:200]}", flush=True)
                return Completion("", 0, 0, time.perf_counter() - start, "error")
        if response.status_code != 200:
            raise RuntimeError(f"vLLM server {response.status_code}: {response.text[:500]}")
        data = response.json()
        choice = data["choices"][0]
        return Completion(
            text=choice["message"]["content"] or "",
            prompt_tokens=data["usage"]["prompt_tokens"],
            completion_tokens=data["usage"]["completion_tokens"],
            seconds=time.perf_counter() - start,
            finish_reason="length" if choice["finish_reason"] == "length" else "stop",
        )


class MLXClient(Client):
    """The local MLX model, one request at a time. For checks on Apple silicon."""

    def __init__(self, model: str, revision: str | None, cache_path: str | Path | None = None):
        super().__init__(cache_path)
        from patent_reasoning.model.generate import MLXGenerator

        self.model, self.revision = model, revision
        self._generator = MLXGenerator(model, revision, max_new_tokens=0)
        self._generate_lock = threading.Lock()

    def identity(self) -> str:
        return f"mlx:{self.model}:{self.revision}"

    def _complete(self, messages, schema, max_tokens):
        with self._generate_lock:
            self._generator.max_new_tokens = max_tokens
            self._generator.constrained = schema is not None
            g = self._generator.generate(messages, [], schema=schema)
        return Completion(g.text, g.prompt_tokens, g.completion_tokens, g.seconds, g.finish_reason)


def from_config(model: dict, seed: int = 0) -> Client:
    """The client a ``params.model`` block describes."""
    if model["backend"] == "vllm_server":
        return VLLMServerClient(model["base_url"], model["served_name"], seed=seed,
                                cache_path=model.get("cache_path"))  # fmt: skip
    if model["backend"] == "mlx":
        return MLXClient(model["id"], model.get("revision"), cache_path=model.get("cache_path"))
    raise ValueError(f"unknown backend {model['backend']!r}")


_current: Client | None = None


def configure(client: Client | None) -> None:
    global _current
    _current = client


def current() -> Client:
    if _current is None:
        raise RuntimeError("no task model configured: call optim.client.configure first")
    return _current
