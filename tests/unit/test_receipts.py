import unittest
from jsrua.runtime.receipts import execution_kind, complete_runs


class ReceiptTests(unittest.TestCase):
    def test_counts_and_consistency(self):
        command = dict(substeps=4)
        def kind(n, m, done, **extra):
            return execution_kind(command, dict(
                requested_steps=n, executed_steps=m, completed=done, **extra))
        self.assertEqual(kind(0, 0, False, plan_status="Fail"), "unexecuted")
        self.assertEqual(kind(4, 0, False), "unexecuted")
        self.assertEqual(kind(4, 2, False), "partial")
        self.assertEqual(kind(4, 4, True, success=False), "complete")
        self.assertEqual(kind(4, 4, True, plan_status="Fail"), "unknown")
        for counts in [(0, 0, True), (3, 3, True), (4, 5, True),
                       (4, 4, False), (4, None, True), (4, True, True)]:
            self.assertEqual(kind(*counts), "unknown")

    def test_never_bridge_a_gap_or_a_failed_command(self):
        rows = [dict(step_idx=i, command=dict(steps=2),
                     result=dict(requested_steps=2, executed_steps=n, completed=n == 2))
                for i, n in [(2, 2), (3, 2), (4, 0), (5, 2), (7, 2), (8, 1), (9, 2)]]
        self.assertEqual(list(complete_runs(rows)), [(2, 3), (5,), (7,), (9,)])
        with self.assertRaises(ValueError):
            list(complete_runs(rows[::-1]))

    def test_matched_prefix_rejects_bad_evidence_before_policy_calls(self):
        from jsrua.runtime.feedback import History
        from jsrua.runtime.receipts import matched_replay

        valid = dict(requested_steps=1, executed_steps=1, completed=True, private=7)
        history = History(({"x": 0}, {"x": 1}), tuple(
            dict(idx=i, state={}, action=dict(steps=1)) for i in (4, 5)))
        calls = []

        def policy(fn, h, a, u):
            self.assertTrue(all(set(row) == {"idx", "action", "state"} for row in a))
            calls.append(fn)
            return {"x": h[-1]["x"] + 1}

        for evidence in ({}, {4: valid}, {5: valid, 6: valid},
                         {5: dict(valid, executed_steps=0, completed=False)}):
            with self.assertRaises(ValueError):
                matched_replay(history, {}, evidence, policy)
        self.assertFalse(calls)
        result = matched_replay(history, {}, {5: valid}, policy)
        self.assertEqual(result["graph"]["nodes"]["x"], [[1, 0]])
        self.assertNotIn("private", repr(result))
        sequence = iter(range(100))
        with self.assertRaises(ValueError):
            matched_replay(history, {}, {5: valid}, lambda *args: {"x": next(sequence)})
