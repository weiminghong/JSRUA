import unittest
from jsrua.runtime.feedback import History, MODES, replay


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.h = History(({'x': 2}, {'x': 3}, {'x': 5, 'other': None}), tuple(
            dict(idx=i, state={'id': i}, action={'amount': 1}) for i in range(7, 10)))
        self.u = {'amount': 10}

    @staticmethod
    def model(name, h, a, u):
        if name == 'choose':
            return {'command': h[-1]['x'] + u['amount'], 'id': a[-1]['state']['id']}
        return {'x': h[-1]['x'] + u['amount'], 'other': None}

    def test_same_choice_different_feedback(self):
        runs = {key: replay(self.h, self.u, key, self.model) for key in MODES}
        self.assertEqual(runs['free'], {'choice': {'command': 15, 'id': 9}})
        self.assertEqual(runs['check']['unchanged_readout'], {'command': 13, 'id': 9})
        self.assertNotIn('candidate', runs['check'])
        for key in ('program', 'graph'):
            self.assertEqual(runs[key]['choice'], runs['free']['choice'])
            self.assertEqual(runs[key]['forecast_readout'], {'command': 14, 'id': 9})
            self.assertEqual(runs[key]['candidate']['x'], 15)
        self.assertEqual(runs['graph']['nodes']['x'], [[3, 0], [4, 1]])
        self.assertEqual(runs['graph']['edges'], [(7, 8), (8, 9)])
        self.assertEqual(runs['program']['trace'][-1]['error'], {'x': 1})

    def test_no_future_or_shared_mutations(self):
        for kind in ('program', 'graph'):
            calls = []
            def evaluate(name, h, a, u):
                if name == 'predict':
                    calls.append((len(h), a[-1]['idx'], u['amount']))
                ans = self.model(name, h, a, u)
                h[-1].clear()
                a[0]['state'].clear()
                u.clear()
                return ans
            replay(self.h, self.u, kind, evaluate)
            self.assertEqual(calls, [(1, 7, 1), (2, 8, 1), (3, 9, 10)])
            self.assertEqual(self.h.records[0]['state'], {'id': 7})
            self.assertEqual(self.u['amount'], 10)

    def test_incomplete_prefix(self):
        with self.assertRaises(ValueError):
            self.h.graph().history(10)
        with self.assertRaises(ValueError):
            History(self.h.observations[:2], self.h.records[::2])
        with self.assertRaises(ValueError):
            History(({'z': float('nan')},), self.h.records[:1])
        with self.assertRaises(ValueError):
            replay(self.h, self.u, 'unknown', self.model)


if __name__ == '__main__':
    unittest.main()
