"""Loopback-only llama.cpp client. Identical prompts may be reused in measured replay experiments only."""

import hashlib
import json
import sqlite3
import ssl
import time

import httpx

# All inference uses literal loopback HTTP URLs. Never load external CAs for these clients.
_LOOPBACK = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
from settings import PORTS, WORK, compact


class ModelFailure(RuntimeError):
    pass


class Local:
    def __init__(self, cache=False, seed=26, temp=0):
        self.client = httpx.Client(verify=_LOOPBACK, timeout=httpx.Timeout(75, connect=3), trust_env=False)
        self.calls = []
        self.seed = seed
        self.temp = temp
        self.db = None
        if cache:
            self.db = sqlite3.connect(WORK / "decisions.sqlite")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS decisions(id TEXT PRIMARY KEY,answer TEXT NOT NULL)"
            )

    def close(self):
        if self.db:
            self.db.close()
        self.client.close()

    def choose(self, model, instruction, view, options):
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (instruction if isinstance(instruction, str) else "")
                    + "\n仅选择下列代码中的一个，输出 JSON 的 choice 字段。可选代码 "
                    + compact(options)
                    + "\n输入 "
                    + compact(view),
                }
            ],
            "temperature": self.temp,
            "seed": self.seed,
            "max_tokens": 48,
            "stream": False,
            "response_format": {
                "type": "json_object",
                "schema": {
                    "type": "object",
                    "properties": {"choice": {"type": "string", "enum": options}},
                    "required": ["choice"],
                    "additionalProperties": False,
                },
            },
        }
        if isinstance(instruction, list):
            if set(view) != {"归档诉求"}:
                raise ValueError("归档角色只允许收到归档诉求")
            payload["messages"] = [*instruction, {"role": "user", "content": view["归档诉求"]}]
        key = hashlib.sha256(("v1-b13332-q4km" + compact(payload)).encode()).hexdigest()
        if self.db:
            cached = self.db.execute("SELECT answer FROM decisions WHERE id=?", (key,)).fetchone()
            if cached:
                self.calls.append(
                    {"model": model, "key": key, "cached": True, "ms": 0, "tokens": 0, "answer": cached[0]}
                )
                return cached[0]
        start = time.perf_counter()
        for attempt in range(2):
            try:
                result = self.client.post(
                    f"http://127.0.0.1:{PORTS[model]}/v1/chat/completions", json=payload
                )
                result.raise_for_status()
                obj = result.json()
                answer = json.loads(obj["choices"][0]["message"]["content"])["choice"]
                if answer not in options:
                    raise ValueError()
                self.calls.append(
                    {
                        "model": model,
                        "key": key,
                        "cached": False,
                        "ms": round(1000 * (time.perf_counter() - start), 2),
                        "tokens": obj["usage"]["total_tokens"],
                        "answer": answer,
                        "tries": attempt + 1,
                    }
                )
                if self.db:
                    self.db.execute("INSERT OR REPLACE INTO decisions VALUES (?,?)", (key, answer))
                    self.db.commit()
                return answer
            except (ValueError, KeyError, IndexError, TypeError, httpx.HTTPError) as ex:
                if attempt:
                    raise ModelFailure(type(ex).__name__) from None
                time.sleep(0.4)


def health():
    state = {}
    with httpx.Client(
        verify=_LOOPBACK, timeout=httpx.Timeout(2.5, connect=0.30), trust_env=False
    ) as client:
        for name, port in PORTS.items():
            try:
                r = client.get(f"http://127.0.0.1:{port}/v1/models")
                state[name] = r.is_success and any(x["id"] == name for x in r.json()["data"])
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                state[name] = False
    return state
