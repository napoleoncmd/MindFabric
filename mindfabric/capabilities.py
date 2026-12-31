"""Exact, trusted commands. Never interpret provider output as instructions."""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import operator
import re
from typing import Callable


@dataclass(frozen=True)
class Capability:
    name: str
    usage: str
    handler: Callable[[str], str]


class Registry:
    """Only trusted local Python code can add a handler."""

    def __init__(self, *capabilities: Capability):
        self._entries = {}
        self.register(Capability("capabilities", "/capabilities", self._help))
        for capability in capabilities:
            self.register(capability)

    def register(self, capability: Capability):
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", capability.name):
            raise ValueError("Invalid command name")
        if capability.name in self._entries or not callable(capability.handler):
            raise ValueError("Duplicate command or invalid handler")
        self._entries[capability.name] = capability

    def _help(self, args: str) -> str:
        return "\n".join(item.usage for item in self._entries.values())

    def dispatch(self, prompt: str) -> str | None:
        """Only recognize an entire single-line slash command."""
        prompt = prompt.strip()
        if not prompt.startswith("/") or len(prompt) > 256 or len(prompt.splitlines()) != 1:
            return None
        name, _, args = prompt[1:].partition(" ")
        capability = self._entries.get(name)
        return capability.handler(args.strip()) if capability else None


def utc_time(args: str) -> str:
    if args:
        return "Usage: /time"
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


NUMBER = r"([+-]?[0-9]{1,16}(?:\.[0-9]{1,12})?)"
EXPRESSION = re.compile(rf"{NUMBER}\s*([+*/-])\s*{NUMBER}")
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def calculate(args: str) -> str:
    match = EXPRESSION.fullmatch(args)
    if not match:
        return "Usage: /calc NUMBER OPERATOR NUMBER (operators + - * /)"
    left, op, right = match.groups()
    with localcontext() as ctx:
        ctx.prec = 56
        if op == "/" and Decimal(right) == 0:
            return "Cannot divide by zero."
        return format(OPS[op](Decimal(left), Decimal(right)).normalize(), "f")


DEFAULT_REGISTRY = Registry(
    Capability("time", "/time", utc_time),
    Capability("calc", "/calc NUMBER OPERATOR NUMBER", calculate),
)
