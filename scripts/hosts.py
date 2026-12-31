#!/usr/bin/env python3
"""Manage independent loopback llama.cpp servers with user systemd and SSH."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import urllib.request

FAST = "mindfabric-fast.service"
TUNNEL = "mindfabric-tunnel.service"
REASONING = "mindfabric-reasoning.service"
SSH = ["ssh", "-T", "-S", "none", "-o", "BatchMode=yes", "-o",
       "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8",
       "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
       "-o", "ServerAliveCountMax=3"]
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def run(command, worker=None, **kwargs):
    if worker:
        command = [*SSH, "--", worker, shlex.join(command)]
    return subprocess.run(command, check=True, text=True, **kwargs)


def launch(unit, command, worker=None):
    run(["systemd-run", "--user", "--collect", "--unit", unit, "--",
         *command], worker)


def stop(unit, worker=None):
    # Treat an already unloaded transient unit as stopped.
    run(["sh", "-ec", 'state=$(systemctl --user show -p LoadState --value "$1"); '
         '[ "$state" = not-found ] || systemctl --user stop "$1"', "stop", unit], worker)


def server(binary, model, alias, port, context, layers, thinking):
    return [binary, "--model", model, "--alias", alias, "--host", "127.0.0.1",
            "--cors-origins", "localhost", "--port", str(port),
            "--ctx-size", str(context), "--parallel", "1",
            "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--gpu-layers", layers, "--jinja", "--reasoning", thinking]


def ready(port, model):
    try:
        with HTTP.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            if json.load(response)["status"] != "ok":
                return False
        with HTTP.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
            return any(row["id"] == model for row in json.load(response)["data"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def start(args):
    worker = args.worker
    home = run(["sh", "-c", 'printf %s "$HOME"'], worker, capture_output=True).stdout
    fast_bin = args.fast_bin or f"{home}/.local/bin/llama-server"
    fast_model = args.fast_model or f"{home}/models/Qwen3-4B-Q4_K_M.gguf"
    for host, binary, model, ports in [
        (worker, fast_bin, fast_model, "sport = :8081"),
        (None, args.reasoning_bin, args.reasoning_model, "( sport = :8081 or sport = :8082 )")
    ]:
        run(["test", "-x", binary], host)
        run(["test", "-r", model], host)
        if run(["ss", "-H", "-lnt", ports], host, capture_output=True).stdout.strip():
            raise RuntimeError(f"Listener already active on {host or 'primary'} ({ports})")

    started = []
    try:
        launch(FAST, server(fast_bin, fast_model, "fast", 8081, args.fast_ctx, "99", "off"), worker)
        started.append((FAST, worker))
        launch(TUNNEL, [*SSH, "-N", "-L", "127.0.0.1:8081:127.0.0.1:8081", "--", worker])
        started.append((TUNNEL, None))
        launch(REASONING, server(args.reasoning_bin, args.reasoning_model, "reasoning", 8082,
                                 args.reasoning_ctx, args.layers, args.thinking))
        started.append((REASONING, None))
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            run(["systemctl", "--user", "is-active", "--quiet", REASONING])
            run(["systemctl", "--user", "is-active", "--quiet", TUNNEL])
            run(["systemctl", "--user", "is-active", "--quiet", FAST], worker)
            if ready(8081, "fast") and ready(8082, "reasoning"):
                print("Both models ready")
                return
            time.sleep(2)
        raise RuntimeError("Timed out waiting for both model aliases")
    except (Exception, KeyboardInterrupt):
        for unit, host in reversed(started):
            try:
                stop(unit, host)
            except subprocess.CalledProcessError:
                print(f"Check {unit} manually", file=sys.stderr)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status"])
    parser.add_argument("--worker")
    parser.add_argument("--fast-bin")
    parser.add_argument("--fast-model")
    parser.add_argument("--reasoning-bin", default=str(Path.home() / ".local/bin/llama-server"))
    parser.add_argument("--reasoning-model", default=str(Path.home() / "models/Qwen3.8-27B-UD-Q4_K_M.gguf"))
    parser.add_argument("--fast-ctx", type=int, default=8192)
    parser.add_argument("--reasoning-ctx", type=int, default=16384)
    parser.add_argument("--layers", default="auto")
    parser.add_argument("--thinking", choices=["on", "off", "auto"], default="auto")
    config = Path.home() / ".config/mindfabric/hosts.json"
    if config.exists():
        try:
            settings = json.loads(config.read_text(encoding="utf-8"))
        except ValueError as error:
            parser.error(f"{config}: {error}")
        fields = {"worker", "fast_bin", "fast_model", "reasoning_bin", "reasoning_model",
                  "layers", "fast_ctx", "reasoning_ctx", "thinking"}
        if not isinstance(settings, dict) or settings.keys() - fields:
            parser.error(f"{config}: expected an object with known launcher settings")
        for key, value in settings.items():
            if key.endswith("_ctx"):
                if type(value) is not int or value <= 0:
                    parser.error(f"{config}: {key} must be a positive integer")
            elif not isinstance(value, str) or not value:
                parser.error(f"{config}: {key} must be a nonempty string")
        parser.set_defaults(**settings)
    if os.environ.get("MINDFABRIC_WORKER"):
        parser.set_defaults(worker=os.environ["MINDFABRIC_WORKER"])
    args = parser.parse_args()
    if args.fast_ctx < 1 or args.reasoning_ctx < 1:
        parser.error("Context sizes must be positive")
    if args.thinking not in ("on", "off", "auto"):
        parser.error("Thinking must be on, off or auto")
    if args.layers != "auto" and not (args.layers.isascii() and args.layers.isdigit()):
        parser.error("Layers must be auto or a non-negative integer")
    if args.action == "status":
        states = {name: ready(port, name) for name, port in [("fast", 8081), ("reasoning", 8082)]}
        print(json.dumps(states))
        return 0 if all(states.values()) else 1
    if not args.worker:
        parser.error("--worker or MINDFABRIC_WORKER is required")
    if args.action == "stop":
        for unit, host in [(TUNNEL, None), (REASONING, None), (FAST, args.worker)]:
            stop(unit, host)
    else:
        start(args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
