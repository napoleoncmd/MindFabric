from unittest import TestCase
from unittest.mock import patch

from mindfabric.capabilities import Capability, Registry
from mindfabric.memory import WorkingMemory
from mindfabric.router import check_completion, needs_escalation, route


def chat(text, **opts):
    return dict(messages=[dict(role="user", content=text)], **opts)


def reply(content, finish="stop", **fields):
    return {"choices": [{"message": dict(content=content, **fields), "finish_reason": finish}]}


class RoutingTests(TestCase):
    def test_direct_commands(self):
        self.assertEqual(route(chat("/calc -0.1 + 0.3")).answer, "0.2")
        self.assertIn("zero", route(chat("/calc 7 / 0")).answer)
        self.assertIn("Usage", route(chat("/calc arbitrary()")).answer)
        self.assertIn("/time", route(chat("/capabilities")).answer)
        self.assertTrue(route(chat("/time")).answer.endswith("+00:00"))

    def test_trusted_extension_only_runs_for_single_plain_turn(self):
        calls = []
        def echo(arg):
            calls.append(arg)
            return arg
        command = Capability("echo", "/echo MESSAGE", echo)
        registry = Registry(command)
        with self.assertRaises(ValueError):
            registry.register(command)
        request = chat("/echo hello")
        self.assertEqual(route(request, registry).answer, "hello")
        for options in [dict(model="fast"), dict(model="reasoning"),
                        dict(tools=[{}]), dict(response_format={"type": "json_object"})]:
            self.assertIsNone(route(dict(request, **options), registry).answer)
        for text in ["say /echo hi", "/echo hi\n/echo bye", "/echoes hi"]:
            self.assertIsNone(route(chat(text), registry).answer)
        request["messages"].insert(0, {"role": "system", "content": "Hi"})
        self.assertIsNone(route(request, registry).answer)
        self.assertEqual(calls, ["hello"])

    def test_route_examples(self):
        for text, model, intent in [
            ("Hello", "fast", "chat"),
            ("Summarize this message", "fast", "transformation"),
            ("Debug my traceback", "reasoning", "programming"),
            ("Compare three solutions", "reasoning", "analysis"),
            ("Design a new API", "reasoning", "planning"),
            ("a" * 6000, "reasoning", "context"),
            ([dict(type="text", text="Fix the bug")], "reasoning", "programming"),
        ]:
            with self.subTest(intent=intent):
                d = route(chat(text, model="mindfabric"))
                self.assertEqual((d.route, d.intent), (model, intent))
        self.assertEqual(route(chat("debug", model="fast")).route, "fast")
        self.assertEqual(route(chat("hi", tools=[{}] * 9)).route, "reasoning")
        with self.assertRaises(ValueError):
            route(chat("hi", model="bogus"))

    def test_escalation(self):
        data = chat("hi", response_format={"type": "json_object"})
        self.assertTrue(needs_escalation(data, reply("[]")))
        self.assertIsNone(needs_escalation(data, reply("{}")))
        self.assertIsNone(needs_escalation(data, reply("partial", "length")))
        self.assertIsNone(needs_escalation(data, reply(None, refusal="declined")))
        self.assertIsNone(needs_escalation(dict(data, model="fast"), reply("")))
        self.assertTrue(needs_escalation({}, reply(" ")))

    def test_tool_contract(self):
        body = dict(tools=[dict(type="function", function=dict(
            name="lookup", parameters=dict(required=["id"])))], tool_choice="required")
        self.assertTrue(check_completion(body, reply("hello")))
        for name, args, invalid in [("lookup", '{"id":5}', False), ("other", "{}", True),
                                    ("lookup", "{}", True), ("lookup", "oops", True)]:
            result = reply(None, "tool_calls", tool_calls=[dict(function=dict(name=name, arguments=args))])
            self.assertEqual(bool(check_completion(body, result)), invalid)


class MemoryTests(TestCase):
    def test_isolation_and_history(self):
        m = WorkingMemory(max_turns=1)
        a = chat("first", mindfabric_session="A")
        b = chat("second", mindfabric_session="B")
        m.record(a, reply("a"))
        self.assertEqual(m.prepare(b), b)
        m.record(chat("next", mindfabric_session="A"), reply("b"))
        m.record(a, reply("incomplete", "length"))
        self.assertEqual([x["content"] for x in m.prepare(a)["messages"]], ["next", "b", "first"])
        with self.assertRaises(ValueError):
            m.prepare(m.prepare(a))
        with self.assertRaises(ValueError):
            m.prepare(chat("hi", mindfabric_session="../secret"))

    def test_eviction_and_expiry(self):
        m = WorkingMemory(max_sessions=1, max_chars=5, ttl=10)
        a, b = [chat("hi", mindfabric_session=k) for k in "AB"]
        with patch("mindfabric.memory.monotonic", return_value=0):
            m.record(a, reply("long"))
            self.assertEqual(m.prepare(a), a)
            m.record(a, reply("yes"))
            m.record(b, reply("ok"))
            self.assertEqual(m.prepare(a), a)
            self.assertEqual(len(m.prepare(b)["messages"]), 3)
        with patch("mindfabric.memory.monotonic", return_value=10):
            self.assertEqual(m.prepare(b), b)
