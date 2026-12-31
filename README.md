# MindFabric

MindFabric routes chat requests to two independent local models behind a single OpenAI-compatible Chat Completions endpoint. A small model handles routine tasks while a larger model handles analysis, planning and complex tool workflows. Exact local commands can skip inference entirely.

## Run locally

Use Python 3.10 or later. There are no third-party runtime dependencies. From the repository root, run

```sh
python3 -m mindfabric
```

Open [the routing dashboard](http://127.0.0.1:8787/) and try a direct command even before the models are available.

```sh
curl -i http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"/calc 6 * 7"}]}'
```

The response contains `42` and the header `X-MindFabric-Route: direct`.

To enable generation, follow the [two-host setup](docs/hosts.md) or supply your own loopback OpenAI-compatible servers. Defaults are shown below. For remote inference, forward each remote port to loopback with SSH.

```sh
python3 -m mindfabric \
  --fast-url http://127.0.0.1:8081/v1 --fast-model fast \
  --reasoning-url http://127.0.0.1:8082/v1 --reasoning-model reasoning
```

Use the model IDs advertised by each provider. The gateway listens on IPv4 loopback only. Change the listening port with `--port` and the provider socket timeout in seconds with `--timeout` (default 180).

## Start the full stack

Once you have configured `~/.config/mindfabric/hosts.json` per the [host guide](docs/hosts.md), start both models and the gateway from the repository root with the following command. Run this with the foreground gateway and model servers stopped.

```sh
python3 scripts/hosts.py start && systemd-run --user --collect --unit=mindfabric --working-directory="$PWD" "$(command -v python3)" -m mindfabric
systemctl --user status mindfabric
```

To start just the gateway with existing servers, run only the `systemd-run` portion. Stop the stack with `systemctl --user stop mindfabric && python3 scripts/hosts.py stop`. This transient service lasts until stopped or the user manager exits. Start it again after reboot.

## Connect a client

Use base URL `http://127.0.0.1:8787/v1` and model `auto`. If the client requires a key, use a placeholder such as `local`. MindFabric does not authenticate local callers. Keep the gateway on a trusted host.

| Model | Behavior |
| --- | --- |
| `auto` or `mindfabric` | Use explainable rules to select direct, fast or reasoning |
| `fast` | Pin the fast provider |
| `reasoning` | Pin the reasoning provider |

A simple greeting takes the fast route. Try a planning request with streaming enabled.

```sh
curl -iN http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"Compare two approaches to planning a train trip."}]}'
```

- Send one completion per request (`n=1`), up to 4 MiB of JSON. Chat messages and function tools go to the selected provider. Provider requests use the configured provider model ID. Responses use the requested alias. The final route and request ID are available in response headers.
- Automatic routing retries once on the reasoning model for retryable fast-provider failures or detected invalid nonstreaming replies. Pinned models stay pinned. After streaming starts the gateway cannot retract output or retry. Treat a stream error or missing `[DONE]` as failure.
- Check and authorize all tool calls in your application before taking action. The gateway never executes model-generated tools. Response checks do not validate full JSON schemas, factual correctness or streamed arguments.
- To share text history across routes, include a unique, unguessable `mindfabric_session` string with each new single-user turn. Omit this field when sending your own history. Sessions reside in process memory and disappear on restart. See [routing and memory](docs/routing.md) for rules and bounds.

## Observe and test

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Routing dashboard |
| `GET /health` | Gateway status and provider readiness based on advertised model IDs |
| `GET /metrics` | Process totals and the latest 100 routing decisions without chat text |
| `GET /v1/models` | Client-facing aliases |
| `POST /v1/chat/completions` | JSON response or server-sent events |

Check each provider's `ready` flag separately from gateway status. First-token timing measures the first nonempty streamed content, reasoning or tool delta. Nonstreaming responses report only overall duration. The gateway keeps no on-disk chat log. Each upstream provider has its own logging policy.

Run the test suite with temporary loopback servers and no model downloads.

```sh
python3 -m unittest discover -s tests -v
```
