"""Bounded probe relay; records request metadata and image hashes, never keys."""
import base64
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from ..records import now


def image_hashes(value):
    found = []
    if isinstance(value, dict):
        if value.get('type') == 'input_image' and isinstance(value.get('image_url'), str):
            url = value['image_url']
            if url.startswith('data:') and ';base64,' in url:
                found.append(hashlib.sha256(base64.b64decode(url.split(',', 1)[1], validate=True)).hexdigest())
        for child in value.values():
            found.extend(image_hashes(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(image_hashes(child))
    return found


@contextmanager
def relay(upstream, output, *, max_requests=12, timeout=30, request_interval_seconds=0, direct=False):
    if not math.isfinite(request_interval_seconds) or request_interval_seconds < 0:
        raise ValueError('Request interval must be finite and nonnegative')
    output = Path(output)
    lock = threading.Lock()
    pacing_lock = threading.Lock()
    state = {'requests': 0, 'last_upstream_start': None}
    open_upstream = build_opener(ProxyHandler({})).open if direct else urlopen

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path not in {'/responses', '/responses/compact'}:
                self.send_error(404)
                return
            length = int(self.headers.get('Content-Length', '0'))
            if length < 0 or length > 32 * 1024**2:
                self.send_error(413)
                return
            body = self.rfile.read(length)
            with lock:
                state['requests'] += 1
                number = state['requests']
            if number > max_requests:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":{"code":"probe_budget_exhausted","message":"Diagnostic request budget exhausted"}}')
                return
            try:
                payload = json.loads(body)
                record = {'at': now(), 'request': number, 'path': self.path,
                          'model': payload.get('model'), 'reasoning': payload.get('reasoning'),
                          'image_sha256': image_hashes(payload.get('input', [])),
                          'tool_names': [t.get('name') for t in payload.get('tools', [])],
                          'parallel_tool_calls': payload.get('parallel_tool_calls')}
                with lock, (output / 'probe_requests.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
                if self.headers.get('Authorization'):
                    headers['Authorization'] = self.headers['Authorization']
                request = Request(upstream.rstrip('/') + self.path, body, headers)
                with pacing_lock:
                    last = state['last_upstream_start']
                    if last is not None:
                        time.sleep(max(0, request_interval_seconds - (time.monotonic() - last)))
                    state['last_upstream_start'] = time.monotonic()
                try:
                    response = open_upstream(request, timeout=timeout)
                except HTTPError as exc:
                    response = exc
                with response:
                    with lock, (output / 'probe_http.jsonl').open('a') as stream:
                        stream.write(json.dumps({'at': now(), 'request': number,
                                                 'http_status': response.status}) + '\n')
                    self.send_response(response.status)
                    self.send_header('Content-Type', response.headers.get('Content-Type', 'application/json'))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = True
                    while block := response.read1(16384):
                        self.wfile.write(block)
                        self.wfile.flush()
            except (OSError, ValueError):
                try:
                    self.send_error(502, 'Probe upstream connection failed')
                except OSError:
                    pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
