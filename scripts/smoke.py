#!/usr/bin/env python3
"""Time streamed chat completions with a short, fixed prompt."""
import argparse
import json
import time
import urllib.request

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def measure(port, model):
    body = {"model": model, "stream": True, "max_tokens": 128, "temperature": 0,
            "messages": [{"role": "user", "content": "Reply with the single word hello."}]}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first_token = first_text = None
    output = []
    with HTTP.open(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if not event.get("choices"):
                continue
            delta = event["choices"][0].get("delta", {})
            text = delta.get("content")
            elapsed = time.perf_counter() - start
            if first_token is None and (text or delta.get("reasoning_content")):
                first_token = elapsed
            if text:
                if first_text is None:
                    first_text = elapsed
                output.append(text)
        else:
            raise RuntimeError(f"{model} stream closed before [DONE]")
    if not "".join(output).strip():
        raise RuntimeError(f"{model} returned no visible text in 128 tokens")
    return {"model": model, "port": port, "first_token_ms": round(1000 * first_token),
            "first_text_ms": round(1000 * first_text),
            "total_ms": round(1000 * (time.perf_counter() - start)), "text": "".join(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", action="store_true", help="test both explicit routes via :8787")
    args = parser.parse_args()
    for port, model in [(8081, "fast"), (8082, "reasoning")]:
        print(json.dumps(measure(8787 if args.gateway else port, model)), flush=True)
