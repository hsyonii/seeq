"""Hardware-independent regression checks for SEEQ decision and send logic."""
import ast
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest


source = Path(__file__).with_name('seeq_final_fixed.py')
tree = ast.parse(source.read_text(encoding='utf-8-sig'))
scope = dict(globals())
exec(compile(ast.Module(body=[n for n in tree.body
                             if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                             or (isinstance(n, ast.Assign)
                                 and any(isinstance(target, ast.Name)
                                         and target.id == 'URGENT_EVENTS'
                                         for target in n.targets))],
                        type_ignores=[]), str(source), 'exec'), scope)


class LogicTests(unittest.TestCase):
    def test_centered_approach(self):
        tracker = scope['SimpleTracker']()
        for i, size in enumerate((100, 110, 120)):
            det = {'cls_id': 0, 'box': [320-size/2, 240-size/2, size, size], 'confidence': .9}
            result = tracker.update([det], i*.1, (640, 480))[0]
        self.assertEqual(result['motion'], 0)
        self.assertAlmostEqual(result['ttc'], 1.2)

    def test_stationary_and_detection_gap(self):
        tracker = scope['SimpleTracker']()
        for instant in (0, .1, .2):
            result = tracker.update([{'cls_id': 0, 'box': [200, 200, 100, 100], 'confidence': .9}], instant, (640, 480))[0]
            self.assertIsNone(result['ttc'])
        tracker.update([], .5, (640, 480))
        result = tracker.update([{'cls_id': 0, 'box': [190, 190, 120, 120], 'confidence': .9}], 1.1, (640, 480))[0]
        self.assertIsNone(result['ttc'])

    def test_signal_confirmation_and_dropout(self):
        signal = scope['SignalState']()
        self.assertEqual(signal.update('GREEN', 0), 'ONLY')
        self.assertEqual(signal.update('GREEN', .3), 'ONLY')
        self.assertEqual(signal.update('GREEN', .61), 'GREEN')
        self.assertEqual(signal.update(None, .7), 'GREEN')
        self.assertFalse(signal.confirmed(None, .7))
        self.assertEqual(signal.update(None, 1.21), 'ONLY')
        self.assertEqual(signal.update('GREEN', 3), 'ONLY')

    def test_slow_signal_confirmation(self):
        for colour in ('RED', 'GREEN'):
            for interval in (1., 2.):
                signal = scope['SignalState']()
                self.assertEqual(signal.update(colour, 0), 'ONLY')
                self.assertEqual(signal.update(colour, interval), colour)
                self.assertTrue(signal.confirmed(colour, interval))
                self.assertEqual(signal.update(colour, interval + 4), 'ONLY')
                self.assertFalse(signal.confirmed(colour, interval + 4))

    def test_brief_signal_dropout_requires_reconfirmation(self):
        signal = scope['SignalState']()
        signal.update('GREEN', 0)
        signal.update('GREEN', .7)
        self.assertEqual(signal.update(None, .8), 'GREEN')
        self.assertEqual(signal.update('GREEN', .9), 'GREEN')
        self.assertFalse(signal.confirmed('GREEN', .9))
        self.assertEqual(signal.update('GREEN', 1.6), 'GREEN')
        self.assertTrue(signal.confirmed('GREEN', 1.6))
        self.assertEqual(signal.update('RED', 1.7), 'ONLY')

    def test_slow_tracker_continuous_frames(self):
        tracker = scope['SimpleTracker']()
        for instant, size in ((0, 100), (1, 120)):
            result = tracker.update([{'cls_id': 0, 'box': [320-size/2, 240-size/2, size, size], 'confidence': .9}], instant, (640, 480))[0]
        self.assertAlmostEqual(result['ttc'], 6.)

    def test_logger_multiple_records(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = scope['EventLogger'](directory)
            for _ in range(2):
                logger.record({'event': 'GO', 'message': 'test', 'ttc': None, 'timestamp': 0}, 'SENT')
            logger.close()
            self.assertFalse(logger.thread.is_alive())
            self.assertEqual(logger.pending.unfinished_tasks, 0)
            with next(Path(directory).glob('*.csv')).open(encoding='utf-8-sig', newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def check_queue(self, camera_failure=False):
        class Logger:
            def record(self, data, status, objects):
                statuses.append(status)
        class Client:
            def send(self, message):
                sent.append(json.loads(message))
        server = scope['AppServer'].__new__(scope['AppServer'])
        server._lock = threading.Lock()
        server._time_sync_anchor = (time.time(), time.monotonic())
        server._time_sync_notice_printed = False
        server._client = Client()
        server._connection_generation = 1
        server._scene_version = 0
        server._camera_generation = 0
        server._scene = None
        server._queued_alerts = set()
        server._last_sent_alert = {}
        server._last_urgent_at = -1e9
        server._stopping = threading.Event()
        server.pending = queue.Queue(maxsize=12)
        server.urgent_pending = queue.Queue(maxsize=4)
        statuses, sent = [], []
        server.logger = Logger()
        server.update_scene('GREEN', False, False, True)
        self.assertTrue(server.send_signal_to_app('GO', 'green'))
        server.update_scene('RED', True, False, False)
        self.assertTrue(server.send_signal_to_app('LEVEL1', 'stop', 1.2))
        if camera_failure:
            server.invalidate_camera()
        worker = threading.Thread(target=server._send_loop)
        worker.start()
        try:
            deadline = time.monotonic() + 2
            while (server.pending.unfinished_tasks or server.urgent_pending.unfinished_tasks) and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertEqual(server.pending.unfinished_tasks, 0)
            self.assertEqual(server.urgent_pending.unfinished_tasks, 0)
        finally:
            server._stopping.set()
            worker.join(2)
        if camera_failure:
            self.assertEqual(statuses, ['STALE_DROPPED', 'STALE_DROPPED'])
            self.assertEqual(sent, [])
            return
        self.assertEqual(statuses, ['SENT', 'STALE_DROPPED'])
        self.assertEqual(len(sent), 1)
        self.assertEqual(set(sent[0]), {'event', 'message', 'ttc', 'timestamp'})
        self.assertEqual(sent[0]['event'], 'LEVEL1')

    def test_stale_scene_and_payload(self):
        self.check_queue()

    def test_camera_failure_invalidates_all_queued_events(self):
        self.check_queue(camera_failure=True)


if __name__ == '__main__':
    unittest.main()
