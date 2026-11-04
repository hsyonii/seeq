"""Run legacy regressions and cross-traffic scenarios against the fixed file."""
import ast
import json
from pathlib import Path
import queue
import threading
import time
import unittest
import test_seeq_logic as base

source = Path(__file__).with_name('seeq_final_fixed.py')
namespace = dict(base.scope)
tree = ast.parse(source.read_text(encoding='utf-8-sig'))
exec(compile(ast.Module(body=[
                            n for n in tree.body
                            if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                            or (isinstance(n, ast.Assign)
                                and any(isinstance(target, ast.Name)
                                        and target.id == 'URGENT_EVENTS'
                                        for target in n.targets))
                        ],
                        type_ignores=[]), str(source), 'exec'), namespace)


class ExistingTests(base.LogicTests):
    def setUp(self):
        self.previous_scope = base.scope
        base.scope = namespace

    def tearDown(self):
        base.scope = self.previous_scope


class CrossingTests(unittest.TestCase):
    def track(self, positions, y=260):
        tracker = namespace['SimpleTracker']()
        results = []
        for i, x in enumerate(positions):
            results.append(tracker.update([{'cls_id': 0, 'box': [x, y, 80, 80],
                                            'confidence': .9}], i * .2, (640, 480))[0])
        return results

    def test_fast_left_to_right_without_expansion(self):
        first, second, third = self.track([0, 100, 200])
        self.assertEqual(first['track_id'], third['track_id'])
        self.assertIsNone(second['ttc'])
        self.assertAlmostEqual(namespace['crossing_time'](second, (640, 480)), .024)
        self.assertEqual(namespace['crossing_time'](third, (640, 480)), 0.)

    def test_right_to_left(self):
        result = self.track([560, 460])[-1]
        self.assertIsNotNone(namespace['crossing_time'](result, (640, 480)))

    def test_departing_and_distant_and_stationary(self):
        for positions, y in (([100, 0], 260), ([460, 560], 260),
                             ([0, 100], 30), ([200, 200], 260)):
            result = self.track(positions, y)[-1]
            self.assertIsNone(namespace['crossing_time'](result, (640, 480)))

    def test_first_frame_has_no_invented_velocity(self):
        self.assertIsNone(namespace['crossing_time'](self.track([200])[0], (640, 480)))

    def test_missed_frame_resets_velocity(self):
        tracker = namespace['SimpleTracker']()
        def det(x):
            return {'cls_id': 0, 'box': [x, 260, 80, 80], 'confidence': .9}
        tracker.update([det(0)], 0, (640, 480))
        tracker.update([det(100)], .2, (640, 480))
        tracker.update([], .4, (640, 480))
        result = tracker.update([det(200)], .6, (640, 480))[0]
        self.assertIsNone(result['velocity'])


class AlertPriorityTests(unittest.TestCase):
    def test_crosswalk_and_level1_share_urgent_priority_over_level2(self):
        statuses, sent = [], []

        class Logger:
            def record(self, data, status, objects=''):
                statuses.append(status)

        class Client:
            def send(self, message):
                sent.append(json.loads(message))

        server = namespace['AppServer'].__new__(namespace['AppServer'])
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
        server.logger = Logger()

        self.assertTrue(server.send_signal_to_app('LEVEL2', 'obstacle'))
        self.assertTrue(server.send_signal_to_app('LEVEL1', 'stop', 1.0))
        self.assertTrue(server.send_signal_to_app('CROSSWALK', 'crosswalk'))
        self.assertFalse(server.send_signal_to_app('GO', 'go'))

        self.assertEqual(server.pending.qsize(), 1)
        self.assertEqual(server.urgent_pending.qsize(), 2)
        server.update_scene('changed', False, False, False)

        worker = threading.Thread(target=server._send_loop)
        worker.start()
        try:
            deadline = time.monotonic() + 2
            while (server.pending.unfinished_tasks or server.urgent_pending.unfinished_tasks) and time.monotonic() < deadline:
                time.sleep(.01)
        finally:
            server._stopping.set()
            worker.join(2)

        self.assertEqual([item['event'] for item in sent], ['LEVEL1', 'CROSSWALK'])
        self.assertEqual([item['message'] for item in sent], ['stop', 'crosswalk'])
        self.assertEqual(statuses, ['SENT', 'SENT', 'STALE_DROPPED'])


if __name__ == '__main__':
    unittest.main()
