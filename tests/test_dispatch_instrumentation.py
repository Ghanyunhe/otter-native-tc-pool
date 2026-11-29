import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dispatch_instrumentation import dispatch_requests


class Runner:
    def _sample(self, logits, mask, rng):
        return rng.randrange(logits)


class DispatchTests(unittest.TestCase):
    def test_preserves_rng_and_method_identity(self):
        runner = Runner()
        rng = random.Random(17)
        reference = random.Random(17)
        mask = object()
        path = {'runner': runner, 'request': ('_sample', (100, mask, rng))}
        output = []
        timings = {'sampling': 0.0}
        dispatch_requests([path], lambda p, value: output.append(value), queued=True, timings=timings)
        self.assertEqual(output, [reference.randrange(100)])
        self.assertEqual(rng.getstate(), reference.getstate())
        self.assertNotIn('_sample', runner.__dict__)
        self.assertIs(path['rng'], rng)
        self.assertIs(path['mask'], mask)

    def test_queued_send_order(self):
        calls = []
        class Ordered:
            def _start(self, value):
                calls.append(('call', value))
                return value
        paths = [{'runner': Ordered(), 'request': ('_start', (i,))} for i in range(2)]
        dispatch_requests(paths, lambda p, value: calls.append(('send', value)),
                          queued=True, timings={'sampling': 0.0})
        self.assertEqual(calls, [('call', 0), ('call', 1), ('send', 0), ('send', 1)])


if __name__ == '__main__':
    unittest.main()
