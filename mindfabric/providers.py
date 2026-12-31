"""Bounded, loopback-only OpenAI-compatible HTTP transport."""
from contextlib import contextmanager
from dataclasses import dataclass
import http.client
import json
from urllib.parse import urlsplit

MAX_RESPONSE = 16 * 1024 * 1024


class ProviderError(Exception):
    def __init__(self, status=502):
        self.status = status
        self.retryable = status >= 500 or status in (408, 429)
        super().__init__("Provider unavailable or returned an invalid response")


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()


def decode(raw):
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected an object")
    encode(value)  # Reject non-finite numbers, including 1e999.
    return value


@dataclass(frozen=True)
class Provider:
    url: str
    model: str
    timeout: float = 180

    def __post_init__(self):
        url = urlsplit(self.url)
        if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost")
                or url.username is not None or url.query or url.fragment
                or url.port == 0 or not self.model or not 0 < self.timeout <= 3600):
            raise ValueError("Use an HTTP loopback base URL, model ID and timeout up to 3600s")

    @contextmanager
    def _request(self, path, body=None):
        url = urlsplit(self.url)
        timeout = self.timeout if body is not None else min(self.timeout, 2)
        conn = http.client.HTTPConnection("127.0.0.1", url.port or 80, timeout=timeout)
        try:
            conn.request("GET" if body is None else "POST", url.path.rstrip("/") + path,
                         body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ProviderError(response.status if 400 <= response.status < 500 else 502)
                yield response
        except TimeoutError as exc:
            raise ProviderError(504) from exc
        except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
            raise ProviderError() from exc
        finally:
            conn.close()

    def health(self):
        try:
            with self._request("/models") as response:
                models = decode(response.read(MAX_RESPONSE + 1)).get("data")
                ready = isinstance(models, list) and any(
                    isinstance(row, dict) and row.get("id") == self.model for row in models)
        except ProviderError:
            ready = False
        return {"ready": ready, "model": self.model}

    def complete(self, payload):
        with self._request("/chat/completions", encode(dict(payload, model=self.model))) as response:
            if payload.get("stream"):
                yield from _events(response)
            else:
                raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    raise ProviderError()
                value = decode(raw)
                choices = value.get("choices")
                if (not isinstance(choices, list) or len(choices) != 1
                        or not isinstance(choices[0], dict)
                        or not isinstance(choices[0].get("message"), dict)):
                    raise ProviderError()
                yield value


def _events(response):
    """Accept SSE comments and multi-line events, require an explicit terminator."""
    data = []
    remaining = MAX_RESPONSE
    started = False
    while remaining > 0:
        line = response.readline(remaining + 1)
        remaining -= len(line)
        if not line or remaining < 0:
            break
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            raw = b"\n".join(data)
            data.clear()
            if raw == b"[DONE]" and started:
                return
            chunk = decode(raw)
            choices = chunk.get("choices")
            if not isinstance(choices, list) or len(choices) > 1:
                raise ProviderError()
            if choices:
                if (not isinstance(choices[0], dict)
                        or not isinstance(choices[0].get("delta"), dict)):
                    raise ProviderError()
                started = True
            elif not started or "usage" not in chunk:
                raise ProviderError()
            yield chunk
    raise ProviderError()
