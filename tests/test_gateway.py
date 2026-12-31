"""End-to-end gateway tests against two local fake HTTP providers."""
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest

from mindfabric.providers import Provider, encode
from mindfabric.server import Gateway


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        assert self.path == "/v1/models"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(encode({"data": [{"id": self.server.label}]}))

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((body, self.headers.get("Authorization")))
        self.send_response(self.server.status)
        self.end_headers()
        if self.server.raw is not None:
            self.wfile.write(self.server.raw)
        elif body.get("stream"):
            for part in ({"role": "assistant"}, {"content": self.server.label}, {}):
                choice = dict(index=0, delta=part, finish_reason=None if part else "stop")
                self.wfile.write(b": tick\n\ndata: " + encode({"choices": [choice]}) + b"\n\n")
            self.wfile.write(b'data: {"choices":[],"usage":{}}\n\ndata: [DONE]\n\n')
        else:
            reply = {"role": "assistant", "content": self.server.label}
            self.wfile.write(encode({"choices": [{"message": reply, "finish_reason": "stop"}]}))


@contextmanager
def serving(server):
    with server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class GatewayTests(unittest.TestCase):
    def setUp(self):
        def start(server):
            context = serving(server)
            self.addCleanup(context.__exit__, None, None, None)
            return context.__enter__()

        def provider(label):
            server = start(ThreadingHTTPServer(("127.0.0.1", 0), Fake))
            server.label = label
            server.calls = []
            server.raw = None
            server.status = 200
            server.backend = Provider(f"http://127.0.0.1:{server.server_port}/v1", label, 3)
            return server

        self.fast = provider("light")
        self.deep = provider("heavy")
        self.gateway = start(Gateway(0, self.fast.backend, self.deep.backend))

    def request(self, path, body=None, **headers):
        conn = HTTPConnection("127.0.0.1", self.gateway.server_port, timeout=4)
        try:
            conn.request("GET" if body is None else "POST", path, body,
                         {"Content-Type": "application/json", "Authorization": "secret", **headers})
            response = conn.getresponse()
            self.status = response.status
            self.route = response.getheader("X-MindFabric-Route")
            data = response.read()
            if response.getheader("Content-Type") == "text/event-stream":
                return [json.loads(line[6:]) if line != b"data: [DONE]" else "DONE"
                        for line in data.splitlines() if line]
            return json.loads(data)
        finally:
            conn.close()

    def chat(self, text="hello", **options):
        return self.request("/v1/chat/completions",
                            encode(dict(messages=[dict(role="user", content=text)], **options)))

    def test_direct(self):
        reply = self.chat("/calc 4 * 4")
        self.assertEqual(reply["choices"][0]["message"]["content"], "16")
        self.assertEqual(self.route, "direct")
        self.assertEqual(self.chat("/time", stream=True)[-1], "DONE")
        self.assertFalse(self.fast.calls or self.deep.calls)

    def test_routing_and_privacy(self):
        self.chat("hello private-data", temperature=0)
        self.assertEqual(self.route, "fast")
        body, key = self.fast.calls[0]
        self.assertEqual((key, body["model"], body["temperature"]), (None, "light", 0))
        self.chat("Analyze the architecture")
        self.assertEqual(self.route, "reasoning")
        self.assertEqual(self.deep.calls[0][0]["model"], "heavy")
        self.chat("Analyze the architecture", model="fast")
        self.assertEqual(self.route, "fast")
        metrics = self.request("/metrics")
        self.assertNotIn("private-data", str(metrics))
        self.assertEqual(metrics["total"], 3)
        self.assertIsNone(metrics["recent"][0]["ttft_ms"])
        self.assertEqual(metrics["recent"][0]["initial"], "fast")

    def test_provider_unavailable(self):
        self.fast.status = 503
        reply = self.chat()
        self.assertEqual(self.route, "reasoning")
        self.assertEqual(reply["model"], "auto")
        self.assertEqual(self.request("/metrics")["escalations"], 1)
        self.chat(model="fast")
        self.assertEqual(self.status, 502)
        self.fast.status = 400
        self.chat()
        self.assertEqual(self.status, 400)
        self.assertEqual(len(self.deep.calls), 1)

    def test_tools(self):
        tools = [{"type": "function", "function": {"name": "ping"}}]
        tool = {"id": "call-1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
        self.deep.raw = encode({"choices": [{"message": {"role": "assistant", "tool_calls": [tool]},
                                             "finish_reason": "tool_calls"}]})
        reply = self.chat(tools=tools, tool_choice="required")
        self.assertEqual(self.route, "reasoning")
        self.assertEqual(self.fast.calls[0][0]["tools"], tools)
        self.assertEqual(reply["choices"][0]["message"]["tool_calls"], [tool])

    def test_session_across_stream_and_routes(self):
        events = self.chat(stream=True, mindfabric_session="test")
        self.assertEqual(events[1]["choices"][0]["delta"]["content"], "light")
        self.assertEqual(events[-1], "DONE")
        self.chat("Analyze this", mindfabric_session="test")
        payload = self.deep.calls[0][0]
        self.assertNotIn("mindfabric_session", payload)
        self.assertEqual([m["content"] for m in payload["messages"]], ["hello", "light", "Analyze this"])

    def test_stream_failure(self):
        self.fast.raw = b"data: broken\n\n"
        self.assertEqual(self.chat(stream=True)[-1], "DONE")
        self.assertEqual(self.route, "reasoning")
        self.fast.raw = b'data: {"choices":[{"delta":{"content":"incomplete"}}]}\n\n'
        events = self.chat(stream=True)
        self.assertIn("error", events[-1])
        self.assertEqual(len(self.deep.calls), 1)

    def test_validation(self):
        for raw in (b"oops", b'{"messages": []}', b'{"messages":[{}]}', b'{"n":NaN}'):
            self.request("/v1/chat/completions", raw)
            self.assertEqual(self.status, 400)
        self.chat(model="missing")
        self.assertEqual(self.status, 400)
        self.request("/v1/chat/completions", b"{}", **{"Content-Type": "text/plain"})
        self.assertEqual(self.status, 415)
        self.request("/v1/chat/completions", b"{}", Origin="http://other.test")
        self.assertEqual(self.status, 403)
        self.request("/metrics", Origin="http://other.test")
        self.assertEqual(self.status, 403)
        with self.assertRaises(ValueError):
            Provider("http://example.test/v1", "model")
        self.assertFalse(self.fast.calls or self.deep.calls)

    def test_discovery(self):
        self.assertEqual({m["id"] for m in self.request("/v1/models")["data"]},
                         {"auto", "mindfabric", "fast", "reasoning"})
        providers = self.request("/health")["providers"]
        self.assertEqual(providers["fast"], {"model": "light", "ready": True})
        self.assertTrue(providers["reasoning"]["ready"])
        self.fast.label = "wrong"
        self.assertFalse(self.request("/health")["providers"]["fast"]["ready"])
