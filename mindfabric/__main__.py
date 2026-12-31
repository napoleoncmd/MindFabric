import argparse

from .providers import Provider
from .server import Gateway


def main():
    parser = argparse.ArgumentParser(description="MindFabric local chat gateway")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--timeout", type=float, default=180, help="Provider socket timeout in seconds")
    for route, port in (("fast", 8081), ("reasoning", 8082)):
        parser.add_argument(f"--{route}-url", default=f"http://127.0.0.1:{port}/v1")
        parser.add_argument(f"--{route}-model", default=route)
    args = parser.parse_args()
    try:
        fast = Provider(args.fast_url, args.fast_model, args.timeout)
        reasoning = Provider(args.reasoning_url, args.reasoning_model, args.timeout)
        server = Gateway(args.port, fast, reasoning)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    with server:
        print(f"MindFabric listening on http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
