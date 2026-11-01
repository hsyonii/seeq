"""Run legacy regressions and cross-traffic scenarios against the fixed file."""
import ast
from pathlib import Path
import unittest
import test_seeq_logic as base

source = Path(__file__).with_name('seeq_final_fixed.py')
namespace = dict(base.scope)
tree = ast.parse(source.read_text(encoding='utf-8-sig'))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))],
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


if __name__ == '__main__':
    unittest.main()
