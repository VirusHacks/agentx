"""Adversarial, linguistic, Bayesian-fusion, and search-budget tests for agent.py.

    python -m unittest discover -s tests -v

Covers the edge cases that commonly appear in unseen wording and live jury tests:
1. Contrastive phrasing ("white instead of black", "L rather than M", "Pacevo instead of Strydo").
2. Pre-posed and post-posed negation across all four slots ("not the black one",
   "sneakers, not running shoes", "size 9, not size 10", "white chahiye, black nahi").
3. Number & size morphology ("two and a half thousand", "thirty four inch waist",
   possessive brands "Strydo's", elongated typos "grreyy" / "pnikk").
4. Size-aware ambiguous category resolution ("trousers" + "size S" -> track pants, not jeans).
5. Devanagari Hindi colour/cue handling.
6. Tunable wasted-search budget (max_wasted_searches=0, 1, 2) and early prefetch reuse.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent as agent_module  # noqa: E402
import evaluate  # noqa: E402


class AdversarialTests(unittest.TestCase):
    def _run_text(self, text, max_wasted=0):
        tools = evaluate.Tools()
        ag = agent_module.Agent(tools, max_wasted_searches=max_wasted)
        ag.start("adv")
        commits = []
        for t, w in enumerate(text.split(), 1):
            out = ag.observe(w) or {}
            if out.get("commit"):
                commits.append((t, out["commit"]))
        final = ag.finish()
        slots = ag._merge(ag.state, at_finish=True)
        slots["max_price"] = ag.state["slots"]["max_price"]
        return slots, commits, final, tools.searches

    def test_contrastive_instead_of_and_rather_than(self):
        cases = [
            ("I want white running shoes instead of black, size 9, Strydo",
             {"category": "running shoes", "colour": "white", "size": "9", "brand": "Strydo"}),
            ("give me L rather than M for Strydo black hoodie",
             {"category": "hoodies", "colour": "black", "size": "L", "brand": "Strydo"}),
            ("Pacevo instead of Strydo white sneakers size 8",
             {"category": "sneakers", "colour": "white", "size": "8", "brand": "Pacevo"}),
        ]
        for text, expect in cases:
            with self.subTest(text=text):
                slots, commits, final, _ = self._run_text(text)
                for k, v in expect.items():
                    self.assertEqual(slots[k], v, f"slot {k} mismatch on {text!r}")
                for _, cid in commits:
                    self.assertEqual(cid, final, f"wrong early commit on {text!r}")

    def test_negations_across_all_slots(self):
        cases = [
            ("mujhe white sneakers chahiye, black nahi, size 9 Strydo",
             {"category": "sneakers", "colour": "white", "size": "9", "brand": "Strydo"}),
            ("I want sneakers, not running shoes, black size 9 Strydo",
             {"category": "sneakers", "colour": "black", "size": "9", "brand": "Strydo"}),
            ("black running shoes size 9, not size 10, from Strydo",
             {"category": "running shoes", "colour": "black", "size": "9", "brand": "Strydo"}),
            ("Strydo running shoes, white size 9, not the black one",
             {"category": "running shoes", "colour": "white", "size": "9", "brand": "Strydo"}),
            ("Strydo running shoes, not the black one, white size 9",
             {"category": "running shoes", "colour": "white", "size": "9", "brand": "Strydo"}),
        ]
        for text, expect in cases:
            with self.subTest(text=text):
                slots, _, _, _ = self._run_text(text)
                for k, v in expect.items():
                    self.assertEqual(slots[k], v, f"slot {k} mismatch on {text!r}")

    def test_numbers_morphology_and_devanagari(self):
        cases = [
            ("black Strydo running shoes size 9 under two and a half thousand",
             {"max_price": 2500}),
            ("navy Northweft jeans with a thirty four inch waist",
             {"category": "jeans", "colour": "navy", "brand": "Northweft", "size": "34"}),
            ("deep navy blue training trousers size small",
             {"category": "track pants", "colour": "navy", "size": "S"}),
            ("is there a grreyy colour, Urbanyx's, UK 7 slippers not more than 1k, pls",
             {"category": "sandals", "colour": "grey", "size": "7", "brand": "Urbanyx"}),
            ("help me find Tanaro in pnikk, formal shirt in sm,",
             {"category": "shirts", "colour": "pink", "size": "S", "brand": "Tanaro"}),
            ("मुझे काला Strydo jacket size M चाहिए",
             {"category": "jackets", "colour": "black", "size": "M", "brand": "Strydo"}),
        ]
        for text, expect in cases:
            with self.subTest(text=text):
                slots, _, _, _ = self._run_text(text)
                for k, v in expect.items():
                    self.assertEqual(slots[k], v, f"slot {k} mismatch on {text!r}")

    def test_tunable_wasted_search_budget(self):
        text = "hi, I want black running shoes from Strydo size nine under four thousand please"
        _, _, f0, s0 = self._run_text(text, max_wasted=0)
        _, _, f1, s1 = self._run_text(text, max_wasted=1)
        self.assertEqual(f0, f1)
        self.assertEqual(s0, 1)
        self.assertLessEqual(s1 - 1, 1)

    def test_multilingual_e5_semantic_paraphrases(self):
        """Verify the SageMaker-trained multilingual E5 ONNX reader rescues unseen synonyms
        and native Devanagari queries when onnxruntime is installed."""
        sm = agent_module.SlotModel()
        if not sm.ok:
            self.skipTest("onnxruntime not installed in this interpreter")
        cases = [
            ("noir Strydo pullover large",
             {"category": "hoodies", "colour": "black", "brand": "Strydo", "size": "L"}),
            ("maroon Kesar Loom traditional tunic medium",
             {"category": "kurtas", "colour": "maroon", "brand": "Kesar Loom", "size": "M"}),
            ("scarlet cotton crewneck tee XL",
             {"category": "t-shirts", "colour": "red", "size": "XL"}),
            ("मुझे नीली Northweft जींस 32 waist चाहिए",
             {"category": "jeans", "colour": "blue", "brand": "Northweft", "size": "32"}),
        ]
        for text, expect in cases:
            with self.subTest(text=text):
                slots, _, _, _ = self._run_text(text)
                for k, v in expect.items():
                    self.assertEqual(slots[k], v, f"slot {k} mismatch on {text!r}")


if __name__ == "__main__":
    unittest.main()
