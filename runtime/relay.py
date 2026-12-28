"""T3 Code Responses frontend. Magpie owns account and model routing."""
from __future__ import annotations

import hmac
import http.client
import http.server
import json
from urllib.parse import urlsplit

from handoff import MODEL, SLUG, HEADERS, state_scope, digest, wire

HOST = "127.0.0.1"
PLUGIN_MODEL = "pirten-compact/" + MODEL
BASE = "/codex/v1"
PASSTHROUGH = {"accept", "user-agent", "openai-beta", "originator", "x-client-request-id",
               "x-openai-subagent", "x-codex-window-id", "x-codex-turn-metadata",
               "x-codex-turn-state", "x-openai-client-metadata", *HEADERS}


class RelayRequest(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 90
    server_version = "PirtenCompactRelay/1"
    sys_version = ""

    def log_message(self, *_):
        pass

    def json(self, status, data):
        self.started = True
        payload = wire(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(payload)

    def error(self, status, message):
        self.json(status, {"error": {"message": message, "type": "local_relay_error"}})

    def authorized(self):
        value = self.headers.get_all("Authorization", [])
        return (not self.headers.get_all("Origin") and len(value) == 1 and
                hmac.compare_digest(value[0].encode(), ("Bearer " + self.server.relay_key).encode()))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            return self.json(200, {"status": "ok", "service": "pirten-compact-t3"})
        if path != BASE + "/models":
            return self.error(404, "Unknown T3 relay endpoint")
        if not self.authorized():
            return self.error(401, "T3 relay authentication required")
        self.json(200, {"object": "list", "data": [{"id": SLUG, "object": "model", "owned_by": "pirten"}]})

    def do_POST(self):
        self.started = False
        self.close_connection = True
        try:
            if urlsplit(self.path).path != BASE + "/responses":
                return self.error(404, "Unknown T3 relay endpoint")
            if not self.authorized():
                return self.error(401, "T3 relay authentication required")
            if self.headers.get_all("Transfer-Encoding") or self.headers.get("Content-Encoding", "identity").lower() != "identity":
                return self.error(415, "T3 relay requires an uncompressed request with Content-Length")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 12:
                return self.error(411, "Valid Content-Length required")
            size = int(lengths[0])
            if not 0 < size <= 128 * 1024 * 1024:
                return self.error(413, "Body exceeds size limit")
            raw = self.rfile.read(size)
            body = json.loads(raw)
            if len(raw) != size or not isinstance(body, dict):
                return self.error(400, "Invalid Responses object")
            if body.get("model") not in (SLUG, PLUGIN_MODEL, MODEL):
                return self.error(400, "This T3 relay serves only Pirten GPT-6.3 Astra")
            headers = {k.lower(): v for k, v in self.headers.items() if k.lower() in PASSTHROUGH}
            # Keep Codex Desktop and T3 on separate local state even if they reuse an ID.
            scope = state_scope(headers, body)
            if scope:
                isolated = "t3-" + digest(scope)
                for name in HEADERS:
                    headers.pop(name, None)
                headers["session-id"] = headers["thread-id"] = body["prompt_cache_key"] = isolated
                if isinstance(body.get("client_metadata"), dict):
                    for field in ("thread-id", "thread_id"):
                        if field in body["client_metadata"]:
                            body["client_metadata"][field] = isolated
            body["model"] = PLUGIN_MODEL
            headers.update({"authorization": "Bearer " + self.server.gateway_key,
                            "content-type": "application/json", "accept-encoding": "identity"})
            self.forward(body, headers)
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            if not self.started:
                self.error(400, "Invalid JSON")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            if not self.started:
                try:
                    self.error(502, "Magpie transport closed")
                except OSError:
                    pass
        except (OSError, http.client.HTTPException):
            if not self.started:
                self.error(502, "Magpie gateway unavailable")

    def forward(self, body, headers):
        conn = http.client.HTTPConnection(HOST, self.server.gateway_port, timeout=330)
        try:
            # No redirects or retry at this hop. Leave failover to Magpie.
            conn.request("POST", "/v1/responses", body=wire(body), headers=headers)
            upstream = conn.getresponse()
            self.started = True
            self.send_response(upstream.status)
            for k, v in upstream.getheaders():
                if k.lower() in ("content-type", "content-encoding", "content-length", "retry-after", "x-request-id"):
                    self.send_header(k, v)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = upstream.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
        finally:
            conn.close()
