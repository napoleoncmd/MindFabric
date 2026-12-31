# Independent model hosts

These optional scripts run two llama.cpp servers. Each machine computes its own requests. Only HTTP traffic for the fast model crosses the SSH connection. The gateway and the host launcher have independent lifecycles.

| Model alias | Machine | Loopback port | Default model | Context |
| --- | --- | --- | --- | --- |
| fast | SSH worker | 8081 | Qwen3-4B-Q4_K_M.gguf | 8,192 |
| reasoning | primary | 8082 | Qwen3.8-27B-UD-Q4_K_M.gguf | 16,384 |

## Prepare the hosts

Use Linux machines with active systemd user managers, `ss` from iproute2, and CUDA-enabled llama.cpp builds supporting `--gpu-layers auto`, flash attention, Q8 KV cache, `--reasoning` and `--cors-origins localhost`. Place each trusted model under the corresponding user's `~/models` after verifying its checksum and terms. The default executable is `~/.local/bin/llama-server` on each host. Install shared libraries so these binaries run from the systemd user environment.

From the primary, verify the SSH worker host key and configure key-based login. Check that `ssh -o BatchMode=yes worker systemctl --user status` works with your worker alias. The launcher requires a known host key and never prompts for a password. Free port 8081 on both machines and 8082 on the primary. Check for other GPU workloads before starting.

On the primary, save your settings outside the checkout at `~/.config/mindfabric/hosts.json`. The minimum configuration for the default paths is

```json
{"worker": "worker"}
```

The worker accepts an SSH alias or a user and host. Optional keys `fast_bin`, `fast_model`, `reasoning_bin` and `reasoning_model` accept absolute paths on their respective machines. Use integer values for `fast_ctx` and `reasoning_ctx`. The fast server requests 99 GPU layers and disables thinking. The reasoning server defaults to `"layers": "auto"` and `"thinking": "auto"`. Set layers to a quoted integer to force a particular offload count or set thinking to `"on"` or `"off"`. Reduce layers or context if memory is tight. Both servers use one slot each.

Command-line options override the file. The environment variable `MINDFABRIC_WORKER` overrides the configured worker unless `--worker` is supplied. Run `python3 scripts/hosts.py --help` for all flags.

## Start and verify

Run from the checkout on the primary.

```sh
python3 scripts/hosts.py start
python3 scripts/hosts.py status
python3 scripts/smoke.py
```

Startup creates transient user units for the fast server, the loopback SSH tunnel and the reasoning server. It checks both health endpoints and model aliases, allowing up to four minutes for loading. The status command uses the same checks and exits nonzero if either model is unavailable. All listeners are loopback-only. Other local processes can access these unauthenticated APIs, so use trusted hosts.

Start the gateway as described in the [README](../README.md), then run `python3 scripts/smoke.py --gateway` to exercise both explicit model aliases through port 8787. The smoke test sends a fixed single-word greeting request, streams up to 128 tokens, and reports milliseconds to first token, first visible text and completion. Reasoning tokens can precede visible text. Expect variation from caches, startup and concurrent requests. These timings do not measure sustained generation speed.

## Stop and recover

```sh
python3 scripts/hosts.py stop
```

This interrupts any in-flight model requests and stops the tunnel and both model units. The gateway is separate. Services are transient and do not automatically restart after reboot. If the primary reboots or the tunnel disconnects while the worker keeps running, run `stop` first to release the worker's port, then run `start`. Use the original worker setting when stopping. If the worker is unreachable, stop its unit directly on that machine with `systemctl --user stop mindfabric-fast`.

Check logs on the primary with `journalctl --user -u mindfabric-tunnel -u mindfabric-reasoning -n 50` and on the worker with `journalctl --user -u mindfabric-fast -n 50`. If a port is already occupied, identify its owner with `ss -ltnp` before stopping anything.
