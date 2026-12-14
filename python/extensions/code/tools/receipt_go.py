"""OpenCode Go transport used by the receipt repair benchmark."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MODEL = "deepseek-v4.1-flash"
BASE = "https://opencode.ai/inference/go"
USER_AGENT = "ES-Mind-Code/0.1 receipt-repair"


class ProviderError(RuntimeError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class GoClient:
    def __init__(self, key_file: Path, *, timeout: float = 80):
        self._key = key_file.read_text(encoding="utf-8-sig").strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{20,160}", self._key) is None:
            raise ValueError("the OpenCode Go credential file must contain one API key")
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())
        self.timeout = timeout

    def _request(self, path: str, *, data=None, session: str | None = None) -> dict:
        headers = {
            "Authorization": "Bearer " + self._key,
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if session:
            headers["x-opencode-session"] = session
        if data is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        request = Request(BASE + path, headers=headers, data=data)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                body = response.read(4_000_001)
        except HTTPError as exc:
            with exc:
                code = None
                try:
                    info = json.loads(exc.read(8192))
                    error = info.get("error", {})
                    code = error.get("code") or error.get("type") if isinstance(error, dict) else None
                except (ValueError, AttributeError):
                    pass
                if (not isinstance(code, str) or self._key in code
                        or re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}", code) is None):
                    code = None
            raise ProviderError(f"OpenCode Go HTTP {exc.code}" + (f" ({code})" if code else "")) from None
        except (OSError, URLError) as exc:
            raise ProviderError(f"OpenCode Go transport {type(exc).__name__}") from None
        if len(body) > 4_000_000:
            raise ProviderError("OpenCode Go response exceeded limit")
        try:
            result = json.loads(body.decode().replace(self._key, "[credential removed]"))
        except (UnicodeError, ValueError):
            raise ProviderError("OpenCode Go sent invalid JSON") from None
        if not isinstance(result, dict):
            raise ProviderError("OpenCode Go returned a non-object result")
        return result

    def check_model(self) -> bool:
        result = self._request("/v1/models")
        return any(item.get("id") == MODEL for item in result.get("data", []) if isinstance(item, dict))

    def complete(self, messages: list[dict], max_tokens: int, session: str) -> dict:
        start = time.perf_counter()
        result = self._request(
            "/openai/v1/chat/completions", session=session,
            data={"model": MODEL, "messages": messages, "temperature": 0,
                  "stream": False, "max_tokens": max_tokens},
        )
        choices = result.get("choices") or [{}]
        choice = choices[0]
        return {
            "model": result.get("model"),
            "request_id": result.get("id"),
            "usage": result.get("usage"),
            "text": choice.get("message", {}).get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "latency_s": round(time.perf_counter() - start, 3),
        }
