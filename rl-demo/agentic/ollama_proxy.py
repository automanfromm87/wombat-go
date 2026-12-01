"""A logging pass-through proxy between wombatd and a local Ollama.

wombatd sends its chat requests to the proxy (model.base_url
http://127.0.0.1:11500/v1); the proxy forwards each request unchanged to
Ollama on 127.0.0.1:11434, streams the response back unchanged, and
appends {request, response} to a JSONL log. It changes nothing; the log
is how build_wombat_dataset.py learns the exact system prompt and tool
list wombat sends, and an audit trail of every eval episode.

Local only: it binds to 127.0.0.1 and forwards only to 127.0.0.1.

Usage (from rl-demo/):

    uv run python agentic/ollama_proxy.py --log outputs/wombat-requests.jsonl
"""

from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_HOST, UPSTREAM_PORT = "127.0.0.1", 11434
_log_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # close-delimited bodies: simple streaming
    log_path = ""

    def _forward(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        upstream = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=600)
        upstream.request(self.command, self.path, body=body or None, headers=headers)
        resp = upstream.getresponse()
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        captured = []
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            captured.append(chunk)
            self.wfile.write(chunk)
            self.wfile.flush()
        upstream.close()
        try:
            request_json = json.loads(body) if body else None
        except ValueError:
            request_json = body.decode("utf-8", "replace")
        entry = {"ts": time.time(), "method": self.command, "path": self.path, "status": resp.status,
                 "request": request_json, "response": b"".join(captured).decode("utf-8", "replace")}
        with _log_lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    do_GET = _forward
    do_POST = _forward

    def log_message(self, fmt, *args):  # keep stderr quiet
        return


def main() -> None:
    p = argparse.ArgumentParser(description="Logging pass-through proxy to a local Ollama.")
    p.add_argument("--port", type=int, default=11500)
    p.add_argument("--log", required=True)
    args = p.parse_args()
    Handler.log_path = args.log
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"proxy 127.0.0.1:{args.port} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}, log {args.log}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
