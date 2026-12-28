"""Loopback-only Responses adapter for Magpie's Pirten Astra endpoint."""
from __future__ import annotations

import argparse
import collections
import contextlib
import gzip
import hmac
import http.client
import http.server
import json
import logging
import os
import re
import socket
import ssl
import sys
import threading
import time
import uuid

from summarize import Summarizer
from relay import RelayRequest
from handoff import (MODEL, SLUG, CALLS, WINDOW, INPUT_LIMIT, LIMIT, LABEL, Meter, digest, wire, turns,
                     state_scope, is_compact, prepare, text, completed_batch, HEADERS)

HOST = "127.0.0.1"
UPSTREAM = "free.pirten.com"
ENDPOINT = "/v1/responses"
LOG = logging.getLogger("pirten")
DROP = {"host", "connection", "content-length", "keep-alive", "proxy-authenticate",
        "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
        "accept-encoding", "content-encoding", "expect"}
FORWARD_HEADERS = {"authorization", "accept", "content-type", "user-agent", "openai-beta",
                   "originator", "x-client-request-id", "x-openai-subagent", "x-codex-window-id",
                   "x-codex-turn-metadata", "x-openai-client-metadata", "x-codex-turn-state", *HEADERS}
FAILURES = ("session_turn_limit_exceeded", "context_length_exceeded", "context_window_exceeded",
            "input_too_long", "max_input_tokens_exceeded", "session_call_limit_exceeded")
LIMIT_MSG = re.compile(
    r"(?:100\s*(?:轮|次)|单会话|当前会话).{0,80}(?:上限|新开|新建|已满)|"
    r"(?:上限|已满|超出|超过|达到).{0,55}(?:100\s*(?:轮|次)|[0-9]+[kK万]?\s*(?:输入|tokens?)|输入上下文)|"
    r"(?:输入|上下文|请求体).{0,32}(?:过长|超限|太长|超过.{0,16}(?:限制|上限|token|[0-9]+[kK万]))|"
    r"(?:context (?:window|length)|input tokens?|session (?:call|turn) limit).{0,60}(?:exceed|limit|too (?:long|large)|maximum)|"
    r"maximum context length|context_length_exceeded|too many input tokens", re.I)


def rejected(status, raw):
    """Retry only an explicit size/turn rejection before any model output."""
    if status not in (400, 413, 422) or not raw:
        return False
    try:
        obj = json.loads(raw)
        e = obj.get("error", obj) if isinstance(obj, dict) else {}
        if not isinstance(e, dict):
            e = {"message": str(e)}
        if e.get("code") in FAILURES:
            return True
        msg = str(e.get("message", ""))
    except (ValueError, TypeError):
        msg = raw[:1600].decode("utf8", "replace")
    return bool(LIMIT_MSG.search(msg[:1800]))


class Upstream:
    """Small per-process TLS pool. Reuse only clean, fully drained connections."""
    def __init__(self):
        self.pool = []
        self.mu = threading.Lock()
        self.ctx = ssl.create_default_context()

    @contextlib.contextmanager
    def acquire(self):
        import select
        c = None
        with self.mu:
            while self.pool:
                at, previous = self.pool.pop()
                try:
                    sock = previous.sock
                    if (sock and time.monotonic()-at < 45 and not sock.pending()
                            and not select.select([sock],[],[sock],0)[0]):
                        c = previous
                        break
                except OSError:
                    pass
                previous.close()
        if c is None:
            for attempt in range(2):
                c = http.client.HTTPSConnection(UPSTREAM,timeout=35,context=self.ctx)
                try:
                    c.connect()
                    c.sock.settimeout(300)
                    break
                except (ssl.SSLEOFError, ConnectionResetError, TimeoutError):
                    # Retry only the handshake. No request has been written.
                    c.close()
                    if attempt:
                        raise
        try:
            yield c
            if c.sock and getattr(c,"_can_reuse",False):
                with self.mu:
                    if len(self.pool) < 4:
                        c._can_reuse = False
                        self.pool.append((time.monotonic(),c))
                        c = None
        finally:
            if c is not None:
                c.close()


class State:
    """Bounded in-memory session metadata, independent of Magpie account files."""
    def __init__(self):
        self.locks = [threading.RLock() for _ in range(257)]
        self.mu = threading.Lock()
        self.entries = collections.OrderedDict()

    def lock(self, key):
        return self.locks[int(key[:8], 16) % len(self.locks)]

    def read(self, key, items):
        with self.mu:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                return dict(entry)
        return {"calls": turns(items), "round": 0, "usage": 0}

    def save(self, key, state):
        with self.mu:
            self.entries[key] = dict(state)
            self.entries.move_to_end(key)
            if len(self.entries) > 1024:
                self.entries.popitem(last=False)


def local_response(note):
    rid = "resp_" + uuid.uuid4().hex
    item = {"type":"message", "role":"assistant", "id":"msg_"+uuid.uuid4().hex,
            "status":"completed", "content":[{"type":"output_text","text":note,"annotations":[]}]}
    return {"id":rid,"object":"response","created_at":int(time.time()),"model":MODEL,
            "status":"completed","output":[item],
            "usage":{"input_tokens":0,"output_tokens":0,"total_tokens":0}}


def sse(reply):
    msg = reply["output"][0]
    events = [
        ("response.created", {"response":{**reply, "output":[], "status":"in_progress"}}),
        ("response.output_item.added", {"item":{**msg, "content":[], "status":"in_progress"}, "output_index":0}),
        ("response.output_text.delta", {"item_id":msg["id"], "content_index":0,"output_index":0,"delta":text(msg["content"])}),
        ("response.output_text.done", {"item_id":msg["id"], "content_index":0,"output_index":0,"text":text(msg["content"])}),
        ("response.output_item.done", {"item":msg, "output_index":0}),
        ("response.completed", {"response":reply}),
    ]
    return b"".join(b"event: "+typ.encode()+b"\ndata: "+wire({"type":typ,"sequence_number":i,**obj})+b"\n\n"
                    for i,(typ,obj) in enumerate(events))


def has_server_history(body):
    return bool(body.get("previous_response_id") or body.get("conversation"))


def request_headers(headers):
    return {k:v for k,v in headers.items() if k.lower() not in DROP}


def usage_of(obj):
    if not isinstance(obj, dict):
        return 0
    usage = obj.get("usage") or {}
    if not isinstance(usage, dict):
        return 0
    if usage.get("input_tokens") is not None:
        return max(0, int(usage["input_tokens"]))
    if usage.get("output_tokens") is not None:
        return max(0, int(usage.get("total_tokens") or 0) - int(usage["output_tokens"]))
    return 0  # Only the combined total is available. Use the local input meter.


class Service(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 64
    def __init__(self, port, ipc_key, gateway_port, summary_key, relay_key=None, gateway_key=None):
        address = (HOST, port)
        if address[0] != HOST:
            raise ValueError("loopback only")
        self.ipc_key = ipc_key
        self.relay_key = relay_key
        self.gateway_port = gateway_port
        self.gateway_key = gateway_key
        self.state = State()
        self.summarizer = Summarizer(summary_key)
        self.meter = Meter()
        self.connect = Upstream().acquire
        self.counters = collections.Counter()
        self.active = 0
        self.guard = threading.Lock()
        self.batches = collections.OrderedDict()
        super().__init__(address, RelayRequest if relay_key else Request)

    def service_actions(self):
        # RAM only. Forget an inactive checkpoint after 20 minutes.
        with self.guard:
            while self.batches and next(iter(self.batches.values()))[0] < time.monotonic()-1200:
                self.batches.popitem(last=False)

    def remember_batch(self, sid, items, note):
        if not sid:
            return
        batch = completed_batch(items)
        if not batch:
            return
        key = (digest(sid), digest(note))
        with self.guard:
            self.batches[key] = (time.monotonic(), batch)
            self.batches.move_to_end(key)
            if len(self.batches)>32:
                self.batches.popitem(last=False)

    def with_batch(self, sid, body):
        # A Codex-native compact returns text only. Match the exact note we
        # issued in this session. Never interpret user-supplied text as a call.
        if not self.batches:
            return body
        items = body["input"]
        for idx in range(len(items)-1,-1,-1):
            x = items[idx]
            if x.get("role")!="user":
                continue
            content = text(x.get("content")).strip()
            if LABEL not in content[:1700] or not (content.startswith(LABEL) or "another language model" in content[:900].lower()):
                continue
            key = (digest(sid), digest(content[content.index(LABEL):]))
            with self.guard:
                entry = self.batches.get(key)
                if entry and entry[0] < time.monotonic()-1200:
                    self.batches.pop(key,None)
                    entry = None
            if not entry:
                break
            batch = entry[1]
            known = {it.get("call_id") for it in items if it.get("call_id")}
            if any(it.get("call_id") in known for it in batch):
                break
            # Insert already completed history only. Codex never receives a
            # new executable tool request from this cache.
            return {**body,"input":items[:idx+1]+batch+items[idx+1:]}
        return body

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        LOG.error("request aborted")


class Request(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PirtenAstra/1"
    sys_version = ""
    timeout = 90
    def log_message(self,*args):
        pass

    def reply(self, status, data, content="application/json", extra=None):
        self.send_response(status)
        for k,v in extra or []:
            if k.lower() not in DROP | {"content-type", "set-cookie", "server", "date"}:
                self.send_header(k,v)
        self.send_header("Content-Type",content)
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Connection","close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def fail(self, status, msg):
        self.reply(status,wire({"error":{"message":msg,"type":"invalid_request_error","code":"local_adapter_error"}}))

    def do_GET(self):
        if self.path != "/health":
            return self.fail(404,"unknown path")
        self.reply(200,wire({"service":"pirten-astra","pid":os.getpid(),"model":SLUG,"calls":CALLS,
                             "window":WINDOW,"input_limit":INPUT_LIMIT,"tokens":LIMIT,"tool_pairs":True,
                             "thread_scoped_state":True,"multiroute":True,
                             "meter":"o200k_base" if self.server.meter.enc else "estimate",
                             "active":self.server.active,"events":dict(self.server.counters)}))

    def do_POST(self):
        self.started = False
        with self.server.guard:
            self.server.active+=1
        try:
            self.handle_post()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            LOG.info("connection closed")
        except Exception as exc:
            # Never put request headers, messages, key material or full upstream errors into logs.
            LOG.error("adapter error %s", type(exc).__name__)
            if not self.started:
                self.fail(502, "Pirten local adapter: "+type(exc).__name__)
        finally:
            self.close_connection = True
            with self.server.guard:
                self.server.active-=1

    def handle_post(self):
        if self.path.split("?", 1)[0] != ENDPOINT or self.client_address[0] != HOST:
            return self.fail(404, "unknown path")
        headers = {k.lower():v for k,v in self.headers.items()}
        if "origin" in headers or self.headers.get("Transfer-Encoding"):
            return self.fail(403,"invalid transport")
        local = headers.pop("x-pirten-compact-ipc", "")
        if not hmac.compare_digest(local.encode(), self.server.ipc_key.encode()):
            return self.fail(401, "Local plugin authentication required")
        authorization = headers.get("authorization", "")
        if len(self.headers.get_all("Authorization", [])) != 1 or not authorization.startswith("Bearer ") or not authorization[7:].strip():
            return self.fail(401, "Pirten account authentication required")
        route = hmac.digest(self.server.ipc_key.encode(), authorization.encode(), "sha256")
        n = int(self.headers.get("Content-Length", "0"))
        if n < 1 or n > 128*1024*1024:
            return self.fail(413,"unexpected body length")
        raw = self.rfile.read(n)
        if headers.get("content-encoding","identity") == "gzip":
            from io import BytesIO
            with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
                raw = stream.read(128*1024*1024 + 1)
            if len(raw) > 128*1024*1024:
                return self.fail(413, "decoded request exceeds 128 MiB")
        elif headers.get("content-encoding","identity") != "identity":
            return self.fail(415,"unknown content encoding")
        try:
            body = json.loads(raw)
        except ValueError:
            return self.fail(400,"invalid JSON")
        if not isinstance(body, dict):
            return self.fail(400,"invalid request")
        if body.get("model") not in (MODEL, SLUG, "pirten-compact/" + MODEL):
            return self.fail(400, "This adapter serves only Pirten GPT-6.3 Astra")
        body["model"] = MODEL
        if isinstance(body.get("input"), str):
            body["input"] = [{"role": "user", "type": "message", "content": body["input"]}]
        items = body.get("input")
        if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
            return self.fail(400, "Invalid Responses input")
        raw = wire(body)
        # Resolve local conversation scope before stripping Magpie-only headers.
        # X-Magpie-Session must never reach the vendor, but it is the stable
        # conversation id for agents whose protocol Magpie translated.
        scope = state_scope(headers, body)
        # Only send native protocol metadata to the fixed upstream. Magpie and
        # T3 gateway credentials and routing hints never leave loopback.
        headers = request_headers(headers)
        headers = {k:v for k,v in headers.items() if k in FORWARD_HEADERS}
        headers["content-type"] = "application/json"
        if has_server_history(body):
            return self.fail(409, "Pirten Astra compression needs full history in input without previous_response_id or conversation")
        if is_compact(body, headers):
            note = self.server.summarizer.make(items[:-1], headers)
            self.server.remember_batch(scope,items[:-1],note)
            answer = local_response(note)
            self.server.counters["local_compact"] += 1
            LOG.info("local_compact items=%d chars=%d",len(items)-1,len(note))
            if body.get("stream"):
                return self.reply(200,sse(answer),"text/event-stream")
            return self.reply(200,wire(answer))
        if headers.get("x-openai-subagent","") in ("thread_title","guardian","review","memory_consolidation"):
            return self.forward(raw,headers)
        if not scope:
            # No shared "unknown session" bucket. Never mix unrelated histories.
            return self.forward(raw,headers)
        group = digest("pirten\x00"+MODEL+"\x00"+scope)
        with self.server.state.lock(group):
            native = self.server.with_batch(scope,body)
            if native is not body:
                body = native
                items = body["input"]
                self.server.counters["tool_history"] += 1
            state = self.server.state.read(group, items)
            moved = bool(state.get("route") and state["route"] != route)
            reason = ""
            for attempt in range(2):
                out,h,planned,event,size = prepare(
                    body, headers, state, self.server.meter, reason, rotate=moved,
                    note_for=lambda prefix: self.server.summarizer.make(prefix, headers),
                )
                payload = wire(out)
                planned["route"] = route
                def accepted():
                    planned["calls"] = planned.get("calls",0)+1
                    planned.pop("measured",None)
                    planned["usage"] = size
                    self.server.state.save(group,planned)
                    self.server.counters["accepted"] += 1
                    if event:
                        self.server.counters[event] += 1
                        LOG.info("handoff thread=%s reason=%s round=%d input=%d sent=%d tokens~%d",
                                 group[:10],event,planned.get("round"),len(items),len(out["input"]),size)
                def actual(total):
                    if total:
                        planned["usage"] = total
                        planned["measured"] = total
                        self.server.state.save(group,planned)
                retry = self.forward(payload,h,accepted,actual,attempt==0 and len(items)>1)
                if not retry:
                    return
                reason = "rejected"
                LOG.info("explicit limit, one new session thread=%s",group[:10])

    def forward(self, data, headers, accepted=None, actual=None, allow_retry=False):
        with self.server.connect() as conn:
            conn.request("POST", ENDPOINT, body=data, headers=headers)
            res = conn.getresponse()
            ctype = res.getheader("Content-Type","application/json")
            if res.status >= 300 or "event-stream" not in ctype.lower():
                raw = res.read()
                conn._can_reuse = not res.will_close
                if res.getheader("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                if allow_retry and rejected(res.status,raw):
                    return True
                if 200 <= res.status < 300 and accepted:
                    accepted()
                    try:
                        actual(usage_of(json.loads(raw)))
                    except (TypeError,ValueError):
                        pass
                self.started = True
                self.reply(res.status,raw,ctype,res.getheaders())
                return False
            # Buffer only the prelude to catch an early SSE refusal. Once any output
            # is passed to Codex this request can never start another upstream call.
            first = []
            first_size = 0
            failed = False
            while first_size < 128 * 1024:
                line = res.readline()
                if not line:
                    break
                first.append(line)
                first_size += len(line)
                if not line.startswith(b"data:"):
                    continue
                try:
                    ev = json.loads(line[5:])
                except ValueError:
                    break
                typ = ev.get("type")
                if typ in ("response.created","response.in_progress","ping"):
                    continue
                if typ in ("response.failed","error"):
                    failed = True
                    if allow_retry and rejected(400, wire(ev.get("response",ev))):
                        return True
                break
            if accepted and first and not failed:
                accepted()
            self.started = True
            self.send_response(res.status)
            for k,v in res.getheaders():
                if k.lower() not in DROP | {"set-cookie","server","date"}:
                    self.send_header(k,v)
            self.send_header("Connection","close")
            self.close_connection = True
            self.end_headers()
            def emit(line):
                if actual and line.startswith(b"data:") and b"response.completed" in line:
                    try:
                        ev = json.loads(line[5:])
                        if ev.get("type") == "response.completed":
                            actual(usage_of(ev.get("response")))
                    except (TypeError,ValueError):
                        pass
                self.wfile.write(line)
            for line in first:
                emit(line)
            while True:
                line = res.readline()
                if not line:
                    break
                emit(line)
            conn._can_reuse = not res.will_close
        return False


def main():
    parser = argparse.ArgumentParser(description="Pirten Astra local compaction and T3 Responses relay")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--relay", action="store_true", help="serve the T3 Code Responses endpoint")
    parser.add_argument("--port", type=int, default=18742, help="T3 relay listen port (loopback only)")
    parser.add_argument("--gateway-port", type=int, default=os.environ.get("PIRTEN_COMPACT_MAGPIE_PORT", "3425"))
    args = parser.parse_args()
    if not 1 <= args.gateway_port <= 65535 or (args.relay and not 1 <= args.port <= 65535):
        parser.error("ports must be in 1..65535")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if args.relay:
        import getpass
        relay_key = os.environ.get("PIRTEN_COMPACT_T3_KEY")
        gateway_key = os.environ.get("PIRTEN_COMPACT_T3_MAGPIE_KEY")
        if sys.stdin.isatty():
            relay_key = relay_key or getpass.getpass("T3 local API key: ")
            gateway_key = gateway_key or getpass.getpass("Magpie gateway key for T3: ")
        if not valid_key(relay_key) or not valid_key(gateway_key) or relay_key == gateway_key:
            parser.error("provide distinct T3 and Magpie gateway keys through the environment or prompts")
        with Service(args.port, "", args.gateway_port, None, relay_key, gateway_key) as server:
            print(f"T3 Code Responses relay ready at http://{HOST}:{args.port}/codex/v1", flush=True)
            server.serve_forever()
        return
    ipc_key = os.environ.pop("PIRTEN_COMPACT_IPC", "")
    if len(ipc_key) != 64:
        parser.error("missing internal worker authentication")
    summary_key = os.environ.pop("PIRTEN_COMPACT_KEYRUO_KEY", None)
    with Service(0, ipc_key, args.gateway_port, summary_key) as server:
        print(json.dumps({"port": server.server_address[1]}), flush=True)
        def parent_closed():
            sys.stdin.buffer.read(1)
            server.shutdown()
        threading.Thread(target=parent_closed, daemon=True).start()
        server.serve_forever()


def valid_key(key):
    return isinstance(key, str) and bool(re.fullmatch(r"[!-~]{1,2048}", key))


if __name__ == "__main__":
    main()
