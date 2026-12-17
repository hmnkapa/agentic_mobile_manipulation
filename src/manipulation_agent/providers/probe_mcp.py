"""Bounded CPU-only MCP image fixture. Never simulator or benchmark evidence."""
import argparse
import base64
import binascii
import hashlib
import json
from pathlib import Path
import random
import secrets
import struct
import sys
import zlib

from ..contracts import validate, SkillError
from ..records import now, write_json
from ..mcp_schema import schema_for_mcp
from ..tools import tool_specs

VIEWS = ('front', 'back', 'left', 'right')
COLORS = {'red': (230, 20, 20), 'green': (20, 210, 20),
          'blue': (20, 20, 230), 'yellow': (240, 220, 20)}


def png(color):
    def chunk(kind, data):
        return (struct.pack('!I', len(data)) + kind + data
                + struct.pack('!I', binascii.crc32(kind + data) & 0xffffffff))
    width, height = 192, 128
    row = b'\0' + bytes(COLORS[color]) * width
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(row * height)) + chunk(b'IEND', b''))


def view_colors(seed, revision):
    names = list(COLORS)
    random.Random(seed + revision).shuffle(names)
    return dict(zip(VIEWS, names))


class ProbeEpisode:
    def __init__(self, output, seed, max_calls=10):
        self.output, self.seed, self.max_calls = Path(output), seed, max_calls
        self.revision = self.calls = 0
        self.initialized = self.closed = False
        self.feedback_token = secrets.token_hex(8)
        self.validation_catalog = {t['name']: t for t in tool_specs('minimal')}
        self.catalog = {name: {**spec, 'inputSchema': schema_for_mcp(spec['inputSchema'])}
                        for name, spec in self.validation_catalog.items()}

    def snapshot(self):
        frames, blocks = [], []
        for view, color in view_colors(self.seed, self.revision).items():
            data = png(color)
            frame = {'view': view, 'image_ref': f'probe-{self.revision}-{view}',
                     'mime_type': 'image/png', 'width': 192, 'height': 128,
                     'sha256': hashlib.sha256(data).hexdigest()}
            frames.append(frame)
            blocks.extend([{'type': 'text', 'text': 'RGB view=' + view + ', image_ref=' + frame['image_ref']},
                           {'type': 'image', 'data': base64.b64encode(data).decode(), 'mimeType': 'image/png'}])
        return {'observation_mode': 'rgb_only', 'images': frames,
                'capture': {'capture_id': f'probe-{self.revision}', 'captured_at': now(),
                            'sim_step': self.revision}}, blocks

    def call(self, name, arguments):
        self.calls += 1
        images = []
        if self.calls > self.max_calls:
            result = {'ok': False, 'error': {'code': 'probe_call_budget_exhausted'}}
        elif name not in self.catalog:
            result = {'ok': False, 'error': {'code': 'unknown_tool'}}
        else:
            try:
                validate(arguments, self.validation_catalog[name]['inputSchema'])
                result = self.dispatch(name, arguments)
            except (SkillError, ValueError, TypeError):
                result = {'ok': False, 'error': {'code': 'invalid_arguments'}}
            if result.pop('_images', False):
                result['observation'], images = self.snapshot()
        content = [{'type': 'text', 'text': json.dumps(result)}, *images]
        with (self.output / 'probe_mcp_calls.jsonl').open('a') as stream:
            stream.write(json.dumps({'tool': name, 'arguments': arguments, 'result': result}) + '\n')
        return {'content': content, 'isError': False}

    def dispatch(self, name, args):
        if self.closed:
            return {'ok': False, 'closed': True, 'error': {'code': 'probe_closed'}}
        if name == 'initialize':
            self.initialized = True
            return {'ok': True, 'initialized': True, 'revision': self.revision, '_images': True,
                    'validation_level': 'mock_api_protocol_only'}
        if not self.initialized:
            return {'ok': False, 'error': {'code': 'initialize_required'}}
        if name == 'act':
            if (args.get('primitive') != 'wait' or args.get('target') is not None
                    or args.get('revision') != self.revision or self.revision >= 2):
                return {'ok': False, 'error': {'code': 'probe_requires_current_revision_wait'}}
            self.revision += 1
            if self.revision == 1:
                return {'ok': False, 'revision': self.revision, '_images': True,
                        'error': {'code': 'diagnostic_retry', 'message': 'Inspect returned RGB, then wait once more.'}}
            return {'ok': True, 'revision': self.revision, '_images': True, 'feedback_token': self.feedback_token}
        if name == 'finish':
            try:
                answer = json.loads(args['reason'])
            except ValueError:
                answer = None
            valid = (self.revision == 2 and args['outcome'] == 'achieved' and answer == {
                'initial': view_colors(self.seed, 0), 'final': view_colors(self.seed, 2),
                'feedback_token': self.feedback_token})
            if not valid:
                return {'ok': False, 'closed': False, 'error': {'code': 'probe_answer_mismatch',
                        'message': 'Supply initial and final view colors plus the returned feedback_token as JSON in reason.'}}
            self.closed = True
            write_json(self.output / 'probe_mcp_result.json', {
                'passed': True, 'initial_and_final_colors_verified': True, 'feedback_verified': True,
                'validation_level': 'mock_api_protocol_only', 'task_success': None})
            return {'ok': True, 'closed': True}
        return {'ok': False, 'error': {'code': 'probe_requires_wait'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--max-calls', type=int, default=10)
    args = parser.parse_args()
    episode = ProbeEpisode(args.output, args.seed, args.max_calls)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            method = request.get('method')
            if 'id' not in request:
                continue
            if method == 'initialize':
                result = {'protocolVersion': request['params']['protocolVersion'],
                          'capabilities': {'tools': {}},
                          'serverInfo': {'name': 'mas-api-probe-fixture', 'version': '1'}}
            elif method == 'tools/list':
                result = {'tools': list(episode.catalog.values())}
            elif method == 'tools/call':
                result = episode.call(request['params']['name'], request['params'].get('arguments', {}))
            elif method == 'ping':
                result = {}
            else:
                print(json.dumps({'jsonrpc': '2.0', 'id': request['id'],
                                  'error': {'code': -32601, 'message': 'Method not found'}}), flush=True)
                continue
            print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
        except (ValueError, KeyError, TypeError):
            continue


if __name__ == '__main__':
    main()
