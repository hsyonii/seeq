"""Local WebSocket handshake and delivery checks, without camera or inference.

Run: python test_seeq_websocket.py --deps .diagnostic-deps
"""
import argparse
import ast
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deps')
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(Path(args.deps).resolve()))
    import websockets
    from websockets.sync.client import connect
    from websockets.sync.server import serve

    # Reproduce the old constructor against this installed library.
    try:
        old = serve(lambda client: None, '127.0.0.1', 0,
                    ping_interval=5, ping_timeout=5, close_timeout=2)
    except TypeError as exc:
        print(f'OLD STARTUP: {type(exc).__name__}: {exc}')
    else:
        old.shutdown()
        print('OLD STARTUP: supported')

    source = Path(__file__).with_name('seeq_final_fixed.py')
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    namespace = dict(globals(), HOST='127.0.0.1', PORT=0)
    exec(compile(ast.Module(body=[n for n in tree.body
                                 if isinstance(n, ast.ClassDef) and n.name == 'AppServer'],
                            type_ignores=[]), str(source), 'exec'), namespace)

    class Logger:
        def record(self, data, status, objects=''):
            pass

    server = namespace['AppServer'](Logger())
    address = f'ws://127.0.0.1:{server.server.socket.getsockname()[1]}/'
    def wait_connected():
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            server.poll()
            if server.connected_new:
                return
            time.sleep(.01)
        raise AssertionError('New connection not registered')

    def wait_time_synced():
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if server.is_time_synced():
                return
            time.sleep(.01)
        raise AssertionError('App time sync was not registered')

    def send_time_sync(client, timestamp):
        client.send(json.dumps({'event': 'TIME_SYNC', 'timestamp': timestamp}))
        wait_time_synced()

    def check_message(client, event, message, sync_timestamp, ttc=None):
        assert server.send_signal_to_app(event, message, ttc)
        received = json.loads(client.recv(timeout=3))
        assert set(received) == {'event', 'message', 'ttc', 'timestamp'}, received
        assert received['event'] == event and received['message'] == message, received
        assert received['ttc'] == ttc, received
        assert sync_timestamp <= received['timestamp'] < sync_timestamp + 10, received

    try:
        with connect(address, open_timeout=3, close_timeout=1) as client:
            wait_connected()
            assert not server.is_time_synced()
            assert not server.send_signal_to_app('LEVEL2', '동기화 전 전송 보류')
            sync_timestamp = time.time() - 3600
            send_time_sync(client, sync_timestamp)
            check_message(client, 'LEVEL2', '전방에 장애물이 있습니다.', sync_timestamp)
            check_message(client, 'LEVEL1', '전방 위험물 접근중! 즉시 정지하세요.',
                          sync_timestamp, 3.4)
        with connect(address, open_timeout=3, close_timeout=1) as client:
            wait_connected()
            assert not server.is_time_synced()
            assert not server.send_signal_to_app('LEVEL1', '재연결 동기화 전 보류')
            sync_timestamp = time.time() - 7200
            send_time_sync(client, sync_timestamp)
            check_message(client, 'LEVEL1', '재연결 진단', sync_timestamp, 1.2)
        print(f'PASS: websockets {websockets.__version__}: handshake, sync gate, app timestamp, reconnect')
    finally:
        server.close()


if __name__ == '__main__':
    main()
