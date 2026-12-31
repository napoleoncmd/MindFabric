# How MindFabric chooses a route

Send a chat completion with `model` set to `auto` or `mindfabric`. Omitting the field also selects automatic routing. Use `fast` or `reasoning` to pin a request to one provider and skip direct commands and escalation.

The router uses deterministic rules. It makes no inference call to choose a destination. Open the dashboard at [127.0.0.1:8787](http://127.0.0.1:8787/) to see the decision, intent, final destination, elapsed time and any escalation. The response header `X-MindFabric-Route` identifies the final route.

| First matching condition | Route | Example |
| --- | --- | --- |
| Registered command in a single plain user message | direct | `/calc 7 * 6` |
| Tool result, more than eight tools, or at least 6,000 characters of message content | reasoning | Follow-up after a function call |
| Programming, analysis or planning keywords in the latest prompt | reasoning | “Compare these two scheduling strategies.” |
| At least three question marks, 20 newlines, or a fenced code block | reasoning | Multi-part review |
| Other input | fast | “Rewrite this sentence in plain English.” |

The classifier uses English keywords and simple counts. It can misclassify requests, especially in other languages. Pin the model for a known workload. The character threshold is a routing hint and does not guarantee that input fits the chosen provider's context window.

## Direct commands

Try `/capabilities`, `/time` (UTC) or `/calc -1.5 * 4`. The calculator accepts two decimal numbers and one of `+`, `-`, `*` or `/`. Direct commands require one user message, no additional history, and no tool or output format constraints. Unknown commands go through the normal classifier.

Only trusted Python code can register handlers. To extend a custom router, pass a registry to `route`.

```python
from mindfabric.capabilities import Capability, Registry
from mindfabric.router import route

registry = Registry(Capability("ping", "/ping", lambda args: "pong"))
decision = route({"messages": [{"role": "user", "content": "/ping"}]}, registry)
assert decision.answer == "pong"
```

For a custom gateway process, call `DEFAULT_REGISTRY.register(...)` from `mindfabric.capabilities` before starting the server. Keep handlers bounded, read-only and safe to invoke from any local client. Never pass untrusted model output to a handler. Applications own authorization, device controls and validation before any external action.

## Escalation and tools

Automatic fast requests get one retry on the reasoning provider for transient provider failures or a detected completion contract failure. An assistant refusal, content filter or ordinary token limit does not trigger a quality retry. Explicit model requests have no fallback. Once streaming begins, a failed stream cannot be retried transparently.

Non-streaming validation checks empty answers, JSON object mode, requested tool names, JSON argument objects and required keys. It cannot verify factual accuracy or enforce an entire JSON Schema. Validate all returned arguments in your application. For streaming, assemble and validate all fragments before acting on a result. MindFabric forwards function calls to the client and never runs provider-suggested tools.

## Optional working memory

Without a session key, each request contains all its own context. For incremental text chat, add a unique `mindfabric_session` to each turn.

```json
{"model":"auto","mindfabric_session":"demo-7e31","messages":[{"role":"user","content":"Remember that I prefer Celsius."}]}
```

Send only the new user text with the same key on the next turn. Repeat any system or developer instructions before the user message. Send turns in order and wait for each answer. The session key accepts 1–128 ASCII letters, digits, periods, underscores or hyphens. It stays inside the gateway. Anyone with access to the gateway and the key can reuse that conversation, so choose unpredictable keys.

Memory holds completed text exchanges in process memory, excluding tool calls and truncated answers. The limits are 128 sessions, eight pairs and 8,192 characters per session. Oldest entries are dropped first. Sessions expire after 30 minutes without a saved turn and are cleared on restart. The dashboard shows routing metadata without prompt or reply text.
