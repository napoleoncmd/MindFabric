"""Deterministic routing and validation. Decision labels never contain message data."""

from dataclasses import dataclass
import json
import re

from .capabilities import DEFAULT_REGISTRY
from .memory import WorkingMemory, session_id


@dataclass(frozen=True)
class Decision:
    route: str
    reason: str
    intent: str
    complexity: str
    answer: str | None = None


# Ordered by specificity. Consider the latest prompt, not quoted history.
TASKS = (
    ("programming", r"debug|diagnose|refactor|codebase|traceback|stack trace|race condition|implement|fix (?:the |this |a )?(?:bug|code)|write (?:a |an )?(?:python|javascript|rust|program|script|function|code)"),
    ("analysis", r"analy[sz]e|analysis|compare|contrast|trade[- ]?offs?|evaluate|prove|derive|deduce|reason through|step[- ]by[- ]step|solve|explain (?:why|how)|in depth|complex|reasoning"),
    ("planning", r"design|plan|architect(?:ure)?|strategy|optimi[sz]e|multi[- ]?step|investigate"),
)
RULES = [(intent, re.compile(rf"\b(?:{pattern})\b", re.I)) for intent, pattern in TASKS]
SHORT_TASK = re.compile(r"\b(?:summari[sz]e|translate|rewrite|rephrase|extract)\b", re.I)


def route(body: dict, registry=DEFAULT_REGISTRY) -> Decision:
    model = body.get("model", "auto")
    if model not in ("mindfabric", "auto", "fast", "reasoning"):
        raise ValueError("model must be auto, mindfabric, fast or reasoning")
    session_id(body)
    if model in ("fast", "reasoning"):
        return Decision(model, "Explicit model choice", "explicit", "manual")

    messages = body["messages"]
    prompt = messages[-1].get("content")
    if (len(messages) == 1 and messages[0]["role"] == "user"
            and isinstance(prompt, str) and not body.get("tools")
            and not body.get("response_format") and not body.get("tool_choice")
            and body.get("n", 1) == 1):
        answer = registry.dispatch(prompt)
        if answer is not None:
            return Decision("direct", "Exact local command", "command", "simple", answer)

    if messages[-1]["role"] == "tool" or len(body.get("tools") or []) > 8:
        return Decision("reasoning", "Tool workflow", "tools", "high")
    size = sum(len(str(item.get("content") or "")) for item in messages)
    if size >= 6000:
        return Decision("reasoning", "Long conversation", "context", "high")
    if isinstance(prompt, list):
        prompt = " ".join(p.get("text", "") for p in prompt
                          if isinstance(p, dict) and isinstance(p.get("text"), str))
    if not isinstance(prompt, str):
        prompt = ""
    for intent, rule in RULES:
        if rule.search(prompt):
            return Decision("reasoning", "Complex task language", intent, "high")
    if prompt.count("?") >= 3 or prompt.count("\n") >= 20 or "```" in prompt:
        return Decision("reasoning", "Multi-part or code input", "analysis", "high")
    intent = "transformation" if SHORT_TASK.search(prompt) else "chat"
    return Decision("fast", "Short routine request", intent, "low")


def _object(text):
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _check_calls(body, calls):
    if not isinstance(calls, list) or body.get("tool_choice") == "none":
        return "Unexpected tool call"
    tools = {tool["function"]["name"]: tool["function"].get("parameters") or {}
             for tool in body.get("tools") or []
             if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
             and isinstance(tool["function"].get("name"), str)}
    choice = body.get("tool_choice")
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            return "Malformed tool call"
        name = fn.get("name")
        if not isinstance(name, str) or name not in tools:
            return "Unknown tool"
        if isinstance(choice, dict):
            wanted = choice.get("function")
            if not isinstance(wanted, dict) or name != wanted.get("name"):
                return "Wrong tool"
        args = _object(fn.get("arguments"))
        if args is None:
            return "Invalid tool arguments"
        schema = tools[name]
        required = schema.get("required", []) if isinstance(schema, dict) else []
        if isinstance(required, list) and any(k not in args for k in required if isinstance(k, str)):
            return "Missing tool arguments"
    return None


def check_completion(body: dict, completion: dict) -> str | None:
    """Basic response contract only. The caller remains responsible for authorizing actions."""
    choices = completion.get("choices") if isinstance(completion, dict) else None
    if not isinstance(choices, list) or not choices:
        return "Missing choices"
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            return "Malformed reply"
        if message.get("refusal") or choice.get("finish_reason") == "content_filter":
            continue
        calls = message.get("tool_calls")
        if calls:
            error = _check_calls(body, calls)
            if error:
                return error
            continue
        content = message.get("content")
        if choice.get("finish_reason") == "length" and (
                content or message.get("reasoning_content") or message.get("reasoning")):
            continue
        if body.get("tool_choice") == "required" or isinstance(body.get("tool_choice"), dict):
            return "Missing tool call"
        if not isinstance(content, str) or not content.strip():
            return "Empty reply"
        fmt = body.get("response_format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_object" and _object(content) is None:
            return "Invalid JSON object"
    return None


def needs_escalation(body: dict, completion: dict) -> str | None:
    """Retry only detectable contract failures. A length cap or refusal is a valid outcome."""
    if body.get("model", "auto") not in ("mindfabric", "auto"):
        return None
    return check_completion(body, completion)
