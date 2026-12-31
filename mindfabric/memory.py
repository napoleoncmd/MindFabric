"""Opt-in process-local history for incremental text chats."""

from collections import OrderedDict
from threading import Lock
import re
from time import monotonic


def session_id(body: dict) -> str | None:
    if "mindfabric_session" not in body:
        return None
    key = body["mindfabric_session"]
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", key):
        raise ValueError("mindfabric_session requires 1–128 letters, digits, dots, underscores or hyphens")
    return key


class WorkingMemory:
    """Save full pairs, evict oldest first, never mix conversations."""

    def __init__(self, max_sessions=128, max_turns=8, max_chars=8192, ttl=1800):
        if min(max_sessions, max_turns, max_chars, ttl) <= 0:
            raise ValueError("Memory limits must be positive")
        self.limits = (max_sessions, max_turns, max_chars)
        self.ttl = ttl
        self._sessions = OrderedDict()
        self._lock = Lock()

    def _expire(self, now):
        while self._sessions:
            timestamp, _ = next(iter(self._sessions.values()))
            if now - timestamp < self.ttl:
                break
            self._sessions.popitem(last=False)

    def prepare(self, body: dict) -> dict:
        key = session_id(body)
        if key is None:
            return body
        messages = body["messages"]
        if (messages[-1].get("role") != "user"
                or not isinstance(messages[-1].get("content"), str)
                or any(m.get("role") not in ("system", "developer") for m in messages[:-1])
                or body.get("n", 1) != 1):
            raise ValueError("Session memory expects one user text message and optional leading instructions")
        with self._lock:
            self._expire(monotonic())
            _, turns = self._sessions.get(key, (None, []))
            history = [dict(role=role, content=text) for pair in turns
                       for role, text in zip(("user", "assistant"), pair)]
        return {**body, "messages": [*messages[:-1], *history, messages[-1]]}

    def record(self, original_body: dict, completion: dict):
        key = session_id(original_body)
        if key is None:
            return
        choices = completion.get("choices")
        if not choices or choices[0].get("finish_reason") != "stop":
            return
        message = choices[0].get("message", {})
        reply = message.get("content")
        if message.get("tool_calls") or not isinstance(reply, str) or not reply.strip():
            return
        user = original_body["messages"][-1]["content"]
        sessions, turns, chars = self.limits
        with self._lock:
            now = monotonic()
            self._expire(now)
            _, pairs = self._sessions.pop(key, (None, []))
            pairs.append((user, reply))
            while len(pairs) > turns or sum(len(u) + len(a) for u, a in pairs) > chars:
                pairs.pop(0)
            if pairs:
                self._sessions[key] = (now, pairs)
            if len(self._sessions) > sessions:
                self._sessions.popitem(last=False)
