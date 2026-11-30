import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/early_commit'))
from policy import EventGate, PredictionCache

class PolicyTests(unittest.TestCase):
    def test_reconsiders_after_abstaining(self):
        gate=EventGate(max_searches=2, interval=2)
        self.assertTrue(gate.ready(6, ('blue',), True))
        self.assertFalse(gate.ready(7, ('blue',), True))
        self.assertTrue(gate.ready(8, ('blue',), True))
        self.assertTrue(gate.ready(9, ('red',), True))

    def test_budget_does_not_allow_third_search(self):
        gate=EventGate(max_searches=2, interval=2)
        self.assertTrue(gate.can_search())
        gate.searched(); gate.searched()
        self.assertFalse(gate.can_search())
        self.assertTrue(gate.ready(12, ('changed',), True))

    def test_pending_and_committed_states_do_not_probe(self):
        gate=EventGate()
        self.assertFalse(gate.ready(6, ('blue',), False))
        self.assertTrue(gate.ready(7, ('blue',), True))
        gate.committed=True
        self.assertFalse(gate.ready(9, ('red',), True))

    def test_identical_prefix_events_identical_without_request_metadata(self):
        a,b=EventGate(),EventGate()
        history=[(6,('blue',),True),(7,('blue',),False),(8,('blue','M'),True)]
        self.assertEqual([a.ready(*x) for x in history],[b.ready(*x) for x in history])

    def test_cache_requires_exact_words_and_never_guesses_missing_prefix(self):
        cache=PredictionCache()
        cache.add(['blue','shoes'], {'valid':True,'filters':{'colour':'blue'}})
        self.assertEqual(cache(['blue','shoes'])['filters']['colour'],'blue')
        with self.assertRaises(KeyError):cache(['blue'])
        with self.assertRaises(ValueError):cache.add(['blue','shoes'],{'valid':False})

if __name__=='__main__':unittest.main()
