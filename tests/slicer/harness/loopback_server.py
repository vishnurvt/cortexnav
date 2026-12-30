"""A throwaway loopback HTTP server for the Slicer runtime tests. Standard library only."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SLOW_RESPONSE_S = 2.0
EVENT_COUNT = 5
EVENT_INTERVAL_S = 0.2


class LoopbackServer:
    """Serves ``/slow`` (JSON after a delay) and ``/events`` (a stream that then stays open)."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        stop = self._stop

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/slow":
                    stop.wait(SLOW_RESPONSE_S)
                    body = json.dumps({"translation_mm": [11.0, -7.5, 3.25]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for number in range(1, EVENT_COUNT + 1):
                        # Linux shares this clock between processes, and it never steps.
                        data = json.dumps({"number": number, "sent_at": time.monotonic()})
                        self.wfile.write(f"id: {number}\ndata: {data}\n\n".encode())
                        self.wfile.flush()
                        stop.wait(EVENT_INTERVAL_S)
                    # Silent but open: the client has to be able to leave a blocked read.
                    stop.wait()
                else:
                    self.send_error(404)

            def log_message(self, format: str, *args: object) -> None:
                """Keep the test output free of access lines."""

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.port: int = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> LoopbackServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
