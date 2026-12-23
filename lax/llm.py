"""Thin client for local OpenAI-compatible servers, with a resumable JSONL call log."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = {"architect": os.environ.get("ARCHITECT_URL", "http://127.0.0.1:8000/v1"),
       "puppet": os.environ.get("PUPPET_URL", "http://127.0.0.1:8001/v1")}


def chat(model: str, prompt: str, *, max_tokens: int, temperature: float, seed: int, think: bool) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(URL[model] + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    c = r["choices"][0]
    m = c["message"]
    return {"text": m.get("content") or "", "reasoning": m.get("reasoning") or m.get("reasoning_content") or "",
            "finish": c["finish_reason"], "in": r["usage"]["prompt_tokens"],
            "out": r["usage"]["completion_tokens"], "sec": round(time.time() - t, 2)}


def force(model: str, prompt: str, partial: str, lead: str, regex: str, max_tokens: int = 12) -> dict:
    """Continue a truncated answer with `lead` and let the model fill in only what `regex` allows."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": partial + lead}],
            "max_tokens": max_tokens, "temperature": 0.0, "add_generation_prompt": False, "continue_final_message": True,
            "structured_outputs": {"regex": regex}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL[model] + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    m = r["choices"][0]["message"]
    return {"text": (m.get("content") or "") or (m.get("reasoning") or ""), "out": r["usage"]["completion_tokens"]}


class Log:
    """Append-only JSONL keyed by `key`; finished keys are skipped on resume."""

    def __init__(self, path: str):
        self.path, self.lock, self.done = path, threading.Lock(), {}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                try:
                    row = json.loads(line)
                    self.done[row["key"]] = row
                except (ValueError, KeyError):
                    continue  # a half-written last line after a crash

    def put(self, row: dict) -> dict:
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            self.done[row["key"]] = row
        return row

    def run(self, jobs: list, fn, workers: int = 24) -> list:
        """jobs: [(key, args)]. Returns rows in job order, computing only the missing ones."""
        todo = [(k, a) for k, a in jobs if k not in self.done]
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda ka: self.put({"key": ka[0], **fn(*ka[1])}), todo))
        return [self.done[k] for k, _ in jobs]
