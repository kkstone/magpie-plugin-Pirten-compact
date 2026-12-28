from __future__ import annotations

import contextlib
import copy
import http.client
import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))

import bridge  # noqa: E402
from handoff import (CALLS, INPUT_LIMIT, LABEL, LIMIT, MODEL,  # noqa: E402
                     WINDOW, Meter, prepare, state_scope)


class FakeResponse:
    status = 200
    will_close = False

    def __init__(self, payload: bytes):
        self.payload = payload

    def getheader(self, name, default=None):
        values = {
            "content-type": "application/json",
            "content-length": str(len(self.payload)),
        }
        return values.get(name.lower(), default)

    def getheaders(self):
        return [("Content-Type", "application/json")]

    def read(self):
        return self.payload


class FakeConnection:
    def __init__(self, upstream):
        self.upstream = upstream
        self._can_reuse = False

    def request(self, method, path, body=None, headers=None):
        self.upstream.calls.append({
            "method": method,
            "path": path,
            "headers": {k.lower(): v for k, v in (headers or {}).items()},
            "body": json.loads(body),
        })

    def getresponse(self):
        payload = json.dumps({
            "id": "resp_test",
            "object": "response",
            "status": "completed",
            "model": MODEL,
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }],
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        }).encode()
        return FakeResponse(payload)


class FakeUpstream:
    instances = []

    def __init__(self):
        self.calls = []
        FakeUpstream.instances.append(self)

    @contextlib.contextmanager
    def acquire(self):
        yield FakeConnection(self)


class StateScopeTests(unittest.TestCase):
    def test_magpie_session_is_stable_and_ignores_per_request_fields(self):
        headers = {
            "x-magpie-session": "conversation-123",
            "x-client-request-id": "turn-1",
            "x-codex-window-id": "window-1",
        }
        body = {"input": [{"role": "user", "content": "first"}]}
        first = state_scope(headers, body)
        self.assertEqual(first, "conversation-123")
        headers["x-client-request-id"] = "turn-2"
        headers["x-codex-window-id"] = "window-2"
        body["input"].append({"role": "assistant", "content": "next"})
        self.assertEqual(state_scope(headers, body), first)

    def test_magpie_subagents_get_separate_scopes(self):
        root = {"x-magpie-session": "conversation-123"}
        child_a = {**root, "x-magpie-subagent": "child-a"}
        child_b = {**root, "x-magpie-subagent": "child-b"}
        grandchild = {**child_a, "x-magpie-parent-subagent": "parent-a"}
        self.assertNotEqual(state_scope(child_a, {}), state_scope(root, {}))
        self.assertNotEqual(state_scope(child_a, {}), state_scope(child_b, {}))
        self.assertEqual(state_scope(child_a, {}), state_scope({**child_a, "x-client-request-id": "other"}, {}))
        self.assertNotEqual(state_scope(child_a, {}), state_scope(grandchild, {}))
        self.assertEqual(state_scope(root, {}), "conversation-123")

    def test_legacy_codex_thread_isolation_still_works(self):
        headers = {"session-id": "root-session-123", "thread-id": "child-thread-1234"}
        scope = state_scope(headers, {})
        self.assertTrue(scope.startswith("agent:"))
        self.assertNotEqual(scope, state_scope({"session-id": "root-session-123"}, {}))

    def test_no_identity_has_no_scope(self):
        self.assertEqual(state_scope({}, {}), "")

    def test_opening_message_gives_stable_scope_without_headers(self):
        body = {"input": [{"type": "message", "role": "user",
                           "content": [{"type": "input_text", "text": "fix the parser bug"}]}]}
        first = state_scope({}, body)
        self.assertTrue(first.startswith("conv:"))
        body["input"].extend([
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": "checking"}]},
            {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ])
        self.assertEqual(state_scope({}, body), first)
        other = {"input": [{"type": "message", "role": "user",
                            "content": [{"type": "input_text", "text": "write docs"}]}]}
        self.assertNotEqual(state_scope({}, other), first)


class HandoffIntegrationTests(unittest.TestCase):
    def setUp(self):
        FakeUpstream.instances.clear()
        self.original_upstream = bridge.Upstream
        bridge.Upstream = FakeUpstream
        self.service = bridge.Service(0, "ipc-test", 3425, None)
        self.thread = threading.Thread(target=self.service.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.service.server_address[1]

    def tearDown(self):
        self.service.shutdown()
        self.service.server_close()
        self.thread.join(timeout=5)
        bridge.Upstream = self.original_upstream

    def send(self, body, magpie_session=True):
        payload = json.dumps(body).encode()
        headers = {
            "authorization": " ".join(["Bearer", "local", "test"]),
            "content-type": "application/json",
            "x-pirten-compact-ipc": "ipc-test",
            "x-magpie-caller-api": "chat",
            "x-client-request-id": "changes-every-turn",
        }
        if magpie_session:
            headers["x-magpie-session"] = "conversation-from-magpie"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", "/v1/responses", body=payload, headers=headers)
            response = conn.getresponse()
            raw = response.read()
            self.assertEqual(response.status, 200, raw)
            return json.loads(raw)
        finally:
            conn.close()

    def test_handoff_after_78_successful_calls_keeps_one_client_task(self):
        history = [{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "finish this coding task"}],
        }]
        upstream = FakeUpstream.instances[0]
        for call in range(1, 82):
            body = {
                "model": MODEL,
                "instructions": "You are a coding agent.",
                "input": copy.deepcopy(history),
                "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
                "stream": False,
            }
            reply = self.send(body)
            self.assertEqual(reply["id"], "resp_test")
            call_id = f"call_{call}"
            history.extend([
                {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": call_id, "output": "ok"},
            ])

        self.assertEqual(len(upstream.calls), 81)
        self.assertEqual(len(self.service.state.entries), 1)
        handoffs = [
            i + 1 for i, call in enumerate(upstream.calls)
            if any(LABEL in json.dumps(item, ensure_ascii=False) for item in call["body"]["input"])
        ]
        self.assertEqual(handoffs, [CALLS + 1, CALLS + 2, CALLS + 3])
        self.assertGreaterEqual(CALLS + 1, 70)
        self.assertLessEqual(CALLS + 1, 80)

        before = upstream.calls[CALLS - 1]["body"]
        after = upstream.calls[CALLS]["body"]
        self.assertNotIn("prompt_cache_key", before)
        new_segment = after["prompt_cache_key"]
        self.assertTrue(new_segment)
        self.assertEqual(upstream.calls[CALLS + 1]["body"]["prompt_cache_key"], new_segment)

        # Magpie-only headers stay local, and the plugin never injects a new
        # conversation or session header into what the coding tool receives.
        for call in upstream.calls:
            self.assertFalse(any(k.startswith("x-magpie-") for k in call["headers"]))
        self.assertEqual(sorted(p for p in self.service.counters if p == "calls"), ["calls"])
        self.assertEqual(self.service.counters["calls"], 1)
        self.assertEqual(self.service.counters["accepted"], 81)

    def test_handoff_without_any_session_header_keeps_one_client_task(self):
        history = [{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "finish this coding task"}],
        }]
        upstream = FakeUpstream.instances[0]
        for call in range(1, CALLS + 4):
            body = {
                "model": MODEL,
                "instructions": "You are a coding agent.",
                "input": copy.deepcopy(history),
                "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
                "stream": False,
            }
            reply = self.send(body, magpie_session=False)
            self.assertEqual(reply["id"], "resp_test")
            call_id = f"call_{call}"
            history.extend([
                {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": call_id, "output": "ok"},
            ])
        self.assertEqual(len(upstream.calls), CALLS + 3)
        self.assertEqual(len(self.service.state.entries), 1)
        self.assertNotIn("prompt_cache_key", upstream.calls[CALLS - 1]["body"])
        new_segment = upstream.calls[CALLS]["body"]["prompt_cache_key"]
        self.assertTrue(new_segment)
        self.assertEqual(upstream.calls[CALLS + 1]["body"]["prompt_cache_key"], new_segment)
        self.assertIn(LABEL, json.dumps(upstream.calls[CALLS]["body"]["input"], ensure_ascii=False))
        self.assertEqual(self.service.counters["calls"], 1)
        self.assertEqual(self.service.counters["accepted"], CALLS + 3)


class ContextThresholdTests(unittest.TestCase):
    class SizedMeter:
        def __init__(self, *sizes):
            self.sizes = iter(sizes)

        def total(self, body):
            return next(self.sizes, 5_000)

    HEADERS = {"x-magpie-session": "conversation-context", "content-type": "application/json"}

    def body(self):
        return {
            "model": MODEL,
            "instructions": "You are a coding agent.",
            "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
            "input": [
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "finish this task"}]},
                {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
            ],
        }

    def test_context_threshold_matches_official_limits(self):
        # Hand off inside the official 180K-200K range, before the 250K cap.
        self.assertEqual(WINDOW, 872_000)
        self.assertEqual(INPUT_LIMIT, 250_000)
        self.assertGreaterEqual(LIMIT, 180_000)
        self.assertLessEqual(LIMIT, 200_000)
        self.assertLess(LIMIT, INPUT_LIMIT)

    def test_large_context_hands_off_before_call_limit(self):
        state = {"calls": 5, "round": 0, "usage": 0}
        out, headers, planned, event, size = prepare(
            self.body(), self.HEADERS, state, self.SizedMeter(190_000, 5_000))
        self.assertEqual(event, "context")
        self.assertTrue(planned["id"])
        self.assertNotIn("id", state)
        self.assertEqual(out["prompt_cache_key"], planned["id"])
        self.assertEqual(size, 5_000)
        self.assertEqual(planned["calls"], 0)
        self.assertLess(planned["offset"], len(self.body()["input"]))

    def test_context_below_threshold_keeps_segment(self):
        state = {"calls": 5, "round": 0, "usage": 0, "id": "existing-segment"}
        out, headers, planned, event, size = prepare(
            self.body(), self.HEADERS, state, self.SizedMeter(189_999))
        self.assertEqual(event, "")
        self.assertEqual(planned["id"], "existing-segment")
        self.assertEqual(planned["calls"], 5)
        self.assertEqual(size, 189_999)


if __name__ == "__main__":
    unittest.main()
