"""Chat Completions client."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import time
from urllib import error, request
from urllib.parse import urlsplit


class APIError(RuntimeError):
    """API failure with sensitive request and response details omitted."""

    def __init__(self, category: str, message: str):
        self.category = category
        super().__init__(f"{category}: {message}")


@dataclass(frozen=True)
class APIConfig:
    base_url: str
    model: str
    api_key: str
    timeout: float = 60.0
    max_output_tokens: int = 1024
    token_field: str = "max_tokens"
    temperature: float | None = None
    json_mode: bool = False
    max_retries: int = 1
    max_requests: int = 64

    def __repr__(self):
        return f"APIConfig(model={self.model!r}, api_key=<redacted>)"

    def __post_init__(self):
        parts = urlsplit(self.base_url)
        local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not parts.hostname or parts.username or parts.password or parts.query
                or parts.fragment or not (parts.scheme == "https" or (parts.scheme == "http" and local))):
            raise ValueError("base URL must use HTTPS (HTTP only on loopback), without credentials/query/fragment")
        if parts.path.rstrip("/").endswith("/chat/completions"):
            raise ValueError("base URL is the API root, not the full /chat/completions endpoint")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("LLM_MODEL must be nonblank")
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("LLM_API_KEY must be nonblank")
        if any(character in self.api_key for character in "\r\n"):
            raise ValueError("API key must not contain line breaks")
        try:
            parts.port
        except ValueError as exc:
            raise ValueError("invalid API port") from exc
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        for name, minimum in (("max_output_tokens", 1), ("max_retries", 0), ("max_requests", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"invalid {name}")
        if self.token_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("token_field must be max_tokens or max_completion_tokens")
        if self.temperature is not None and (not math.isfinite(self.temperature) or self.temperature < 0):
            raise ValueError("temperature must be finite and nonnegative, or omitted")

    @classmethod
    def from_env(cls, **overrides):
        values = {"base_url": os.environ.get("LLM_BASE_URL", ""),
                  "model": os.environ.get("LLM_MODEL", ""),
                  "api_key": os.environ.get("LLM_API_KEY", ""),
                  "token_field": os.environ.get("LLM_TOKEN_FIELD", "max_tokens")}
        missing = [name for name in ("base_url", "model", "api_key")
                   if not (overrides.get(name) or values[name])]
        if missing:
            raise ValueError("set LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY before running")
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)

    def public(self):
        return {"base_url": self.base_url.rstrip("/"), "model": self.model,
                "timeout": self.timeout, "max_output_tokens": self.max_output_tokens,
                "token_field": self.token_field, "temperature": self.temperature,
                "json_mode": self.json_mode, "max_retries": self.max_retries,
                "max_requests": self.max_requests}


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise APIError("redirect", "redirect refused; check the configured API root")


def summarize_requests(records: list[dict]) -> dict:
    """Summarize HTTP attempts and token counts reported by the provider."""
    usage = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [row["usage"][name] for row in records if name in row["usage"]]
        usage[name] = sum(values) if values else None
    return {"http_requests": len(records), "retry_requests": sum(row["attempt"] > 1 for row in records),
            "failed_requests": sum(not row["ok"] for row in records),
            "http_seconds": sum(row["seconds"] for row in records), "reported_usage": usage,
            "usage_complete": bool(records)
                              and all(row["usage"].get("total_tokens") is not None for row in records)}


class APIModel:
    """Read text responses from the /chat/completions endpoint."""

    def __init__(self, config: APIConfig, on_record=None):
        self.config = config
        self.records: list[dict] = []
        self.task_id = ""
        self.on_record = on_record
        self._calls = 0
        self._opener = request.build_opener(_NoRedirect())

    def _record(self, row):
        self.records.append(row)
        if self.on_record:
            self.on_record(deepcopy(row))

    def complete(self, messages: list[dict[str, str]]) -> str:
        if not messages or any(set(message) != {"role", "content"}
                               or message["role"] not in {"system", "user", "assistant"}
                               or not isinstance(message["content"], str) for message in messages):
            raise ValueError("messages must contain role/content text objects")
        config = self.config
        payload = {"model": config.model, "messages": deepcopy(messages), "stream": False,
                   config.token_field: config.max_output_tokens}
        if config.temperature is not None:
            payload["temperature"] = config.temperature
        if config.json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._calls += 1
        for attempt in range(1, config.max_retries + 2):
            if len(self.records) >= config.max_requests:
                raise APIError("request_budget", "HTTP request budget exhausted for this process")
            row = {"task_id": self.task_id, "call": self._calls, "attempt": attempt,
                   "started_utc": datetime.now(timezone.utc).isoformat(), "ok": False,
                   "status_code": None, "error_category": None, "seconds": 0.0,
                   "response_id": None, "returned_model": None, "usage": {}}
            retryable = False
            started = time.perf_counter()
            try:
                req = request.Request(config.base_url.rstrip("/") + "/chat/completions", data=body,
                                      headers={"Authorization": "Bearer " + config.api_key,
                                               "Content-Type": "application/json"}, method="POST")
                with self._opener.open(req, timeout=config.timeout) as response:
                    row["status_code"] = response.status
                    raw = response.read(2_097_153)
                if len(raw) > 2_097_152:
                    raise APIError("response_size", "response exceeds 2 MiB")
                try:
                    data = json.loads(raw)
                    choice = data["choices"][0]
                    content = choice["message"]["content"]
                    usage = data.get("usage") or {}
                    if not isinstance(usage, dict):
                        usage = {}
                    row["response_id"] = data.get("id") if isinstance(data.get("id"), str) else None
                    row["returned_model"] = data.get("model") if isinstance(data.get("model"), str) else None
                    row["usage"] = {key: value for key, value in usage.items()
                                    if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
                                    and type(value) is int and value >= 0}
                    if choice.get("finish_reason") == "length":
                        raise APIError("truncated", "output truncated; adjust output cap/model settings")
                    if not isinstance(content, str) or not content.strip():
                        raise APIError("empty_content", "no text content; check the model/API dialect")
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    raise APIError("response_schema", "expected choices[0].message.content text") from exc
                row["ok"] = True
            except error.HTTPError as exc:
                row["status_code"] = exc.code
                categories = {401: "authentication", 403: "permission", 404: "endpoint_or_model",
                              429: "rate_or_quota"}
                category = categories.get(exc.code, "server" if exc.code >= 500 else "request")
                retryable = exc.code in {408, 429, 500, 502, 503, 504}
                failure = APIError(category, f"HTTP {exc.code}; check provider settings/account; response body not logged")
                exc.close()
            except (error.URLError, TimeoutError, OSError):
                retryable = True
                failure = APIError("network", "connection failed or timed out; details not logged")
            except APIError as exc:
                failure = exc
            finally:
                row["seconds"] = time.perf_counter() - started
            if row["ok"]:
                self._record(row)
                return content
            row["error_category"] = failure.category
            self._record(row)
            if not retryable or attempt > config.max_retries:
                raise failure
            time.sleep(min(0.5 * 2 ** (attempt - 1), 4.0))
        raise AssertionError("unreachable")
