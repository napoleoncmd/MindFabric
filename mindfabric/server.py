"""OpenAI-compatible chat gateway and in-memory operational telemetry."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from . import router
from .providers import ProviderError, decode, encode

MODELS = ("auto", "mindfabric", "fast", "reasoning")
MAX_REQUEST = 4 * 1024 * 1024


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.recent = deque(maxlen=100)
        self.counts = dict(active=0, total=0, escalations=0, errors=0)

    def begin(self):
        with self.lock:
            self.counts["active"] += 1

    def finish(self, entry):
        with self.lock:
            self.counts["active"] -= 1
            self.counts["total"] += 1
            self.counts["escalations"] += int(entry["escalated"])
            self.counts["errors"] += int(entry["status"] >= 400)
            self.recent.appendleft(entry)

    def snapshot(self):
        with self.lock:
            return dict(self.counts, recent=list(self.recent))


class Gateway(ThreadingHTTPServer):
    def __init__(self, port, fast, reasoning):
        self.providers = {"fast": fast, "reasoning": reasoning}
        self.metrics = Metrics()
        self.memory = router.WorkingMemory()
        super().__init__(("127.0.0.1", port), Handler)

    def handle_error(self, request, client_address):
        # Never include request bodies, headers or exception details in logs.
        print("MindFabric encountered an unexpected request error", flush=True)


def direct_response(entry, answer, model, stream):
    base = dict(id=entry["id"], created=int(time.time()), model=model)
    message = dict(role="assistant", content=answer)
    if stream:
        for delta, finish in ((message, None), ({}, "stop")):
            yield dict(base, object="chat.completion.chunk",
                       choices=[dict(index=0, delta=delta, finish_reason=finish)])
    else:
        yield dict(base, object="chat.completion",
                   choices=[dict(index=0, message=message, finish_reason="stop")])


def validate(body):
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages array")
    for message in messages:
        if (not isinstance(message, dict)
                or message.get("role") not in ("system", "developer", "user", "assistant", "tool")
                or not (isinstance(message.get("content"), (str, list))
                        or (message["role"] == "assistant" and message.get("tool_calls")))):
            raise ValueError("Invalid chat message")
    if not isinstance(body.get("stream", False), bool) or body.get("n", 1) != 1:
        raise ValueError("Use boolean stream and a single completion")
    tools = body.get("tools", [])
    if not isinstance(tools, list) or any(
            not isinstance(t, dict) or t.get("type") != "function"
            or not isinstance(t.get("function"), dict)
            or not isinstance(t["function"].get("name"), str) for t in tools):
        raise ValueError("Expected function tools")
    if "response_format" in body and not isinstance(body["response_format"], dict):
        raise ValueError("Invalid response_format")
    if body.setdefault("model", "auto") not in MODELS:
        raise ValueError("Unknown model. Choose auto, mindfabric, fast or reasoning")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, *args):
        pass

    def _headers(self, status, mime, length=None):
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                         "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        if hasattr(self, "entry"):
            self.send_header("X-MindFabric-Route", self.entry["target"])
            self.send_header("X-Request-Id", self.entry["id"])
        self.end_headers()

    def _json(self, status, data):
        raw = encode(data)
        self._headers(status, "application/json", len(raw))
        self.wfile.write(raw)

    def _error(self, status, message):
        kind = "invalid_request_error" if status < 500 else "server_error"
        self._json(status, {"error": {"message": message, "type": kind, "code": status}})

    def _local(self):
        port = self.server.server_port
        hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        if host not in hosts or (origin and origin != "http://" + host):
            self._error(403, "Local requests only")
            return False
        return True

    def do_GET(self):
        if not self._local():
            return
        path = urlsplit(self.path).path
        if path == "/":
            html = files("mindfabric").joinpath("dashboard.html").read_bytes()
            self._headers(200, "text/html; charset=utf-8", len(html))
            self.wfile.write(html)
        elif path == "/health":
            providers = self.server.providers
            with ThreadPoolExecutor(2) as pool:
                statuses = dict(zip(providers, pool.map(lambda p: p.health(), providers.values())))
            self._json(200, dict(status="ok", providers=statuses))
        elif path == "/metrics":
            self._json(200, self.server.metrics.snapshot())
        elif path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                dict(id=name, object="model", created=0, owned_by="mindfabric")
                for name in MODELS]})
        else:
            self._error(404, "Unknown endpoint")

    def do_POST(self):
        if not self._local():
            return
        if urlsplit(self.path).path != "/v1/chat/completions":
            return self._error(404, "Unknown endpoint")
        if self.headers.get_content_type() != "application/json":
            return self._error(415, "Use application/json")
        if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
            return self._error(411, "A single Content-Length is required")
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= MAX_REQUEST:
                return self._error(413, "Expected a nonempty request up to 4 MiB")
            body = decode(self.rfile.read(size))
            validate(body)
            prepared = self.server.memory.prepare(body)
            decision = router.route(prepared)
        except (ValueError, TypeError, RecursionError, KeyError, AttributeError):
            return self._error(400, "Invalid chat request, model or session")
        self.chat(body, prepared, decision)

    def chat(self, original, prepared, decision):
        start = time.monotonic()
        body = dict(prepared)
        body.pop("mindfabric_session", None)
        stream = body.get("stream", False)
        entry = self.entry = dict(
            id="chatcmpl-" + uuid4().hex, time=datetime.now(timezone.utc).isoformat(),
            initial=decision.route, target=decision.route, reason=decision.reason,
            intent=decision.intent, complexity=decision.complexity, ttft_ms=None,
            status=500, stream=stream, escalated=False)
        self.server.metrics.begin()
        self.streaming = False
        try:
            while True:
                try:
                    if entry["target"] == "direct":
                        replies = direct_response(entry, decision.answer, body["model"], stream)
                    else:
                        replies = self.server.providers[entry["target"]].complete(body)
                    with closing(replies):
                        if stream:
                            completion = self.send_stream(body, replies, start)
                        else:
                            completion = next(replies)
                            completion["model"] = body["model"]
                            if self.can_escalate(body) and router.needs_escalation(body, completion):
                                self.escalate("Fast response failed validation")
                                continue
                            if router.check_completion(body, completion):
                                raise ProviderError()
                            self._json(200, completion)
                    entry["status"] = 200
                    if completion:
                        self.server.memory.record(original, completion)
                    return
                except ProviderError as error:
                    if self.streaming:
                        entry["status"] = 502
                        self.event({"error": {"message": "Upstream stream interrupted",
                                              "type": "server_error"}})
                        return
                    if error.retryable and self.can_escalate(body):
                        self.escalate("Fast provider unavailable")
                        continue
                    entry["status"] = error.status
                    self._error(error.status, str(error))
                    return
        except OSError:
            entry["status"] = 499
        finally:
            entry["duration_ms"] = elapsed(start)
            self.server.metrics.finish(entry)

    def can_escalate(self, body):
        return self.entry["target"] == "fast" and body["model"] in ("auto", "mindfabric")

    def escalate(self, reason):
        self.entry.update(target="reasoning", escalated=True, reason=reason)

    def event(self, chunk):
        self.wfile.write(b"data: " + encode(chunk) + b"\n\n")

    def send_stream(self, body, replies, start):
        text = []
        finish = None
        tools = False
        for chunk in replies:
            chunk["model"] = body["model"]
            if chunk["choices"]:
                choice = chunk["choices"][0]
                delta = choice["delta"]
                tools |= bool(delta.get("tool_calls"))
                content = delta.get("content")
                if content is not None and not isinstance(content, str):
                    raise ProviderError()
                if content:
                    text.append(content)
                if self.entry["ttft_ms"] is None and any(
                        delta.get(k) for k in ("content", "tool_calls", "reasoning", "reasoning_content")):
                    self.entry["ttft_ms"] = elapsed(start)
                finish = choice.get("finish_reason") or finish
            if not self.streaming:
                self._headers(200, "text/event-stream")
                self.streaming = True
            self.event(chunk)
        self.wfile.write(b"data: [DONE]\n\n")
        if text and not tools and finish == "stop":
            return {"choices": [{"message": {"role": "assistant", "content": "".join(text)},
                                 "finish_reason": finish}]}


def elapsed(start):
    return round(1000 * (time.monotonic() - start), 2)
