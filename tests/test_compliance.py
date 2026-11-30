"""Rule-compliance tests for agent.py (standard library only).

    python -m unittest discover -s tests -v

1. Run-time file access: an audit hook records every file opened from agent.py frames while the
   agent runs all 300 dev requests. Only catalogue.csv and files under model/ are allowed; request
   data (dev.jsonl, stress sets, any test file) must never be opened by the agent.
2. Every product id the agent commits to or returns was returned by a counted tools.search() call.
3. No uncounted search path: search.search is wrapped, and every call must come through Tools.
4. Source checks: no product ids, no prices, no product table built from the catalogue.
5. The submitted configuration scores 45.1 on dev with 0 wrong commits and 1.00 searches/request.
"""
import ast
import inspect
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate  # noqa: E402
import search as search_module  # noqa: E402
import agent as agent_module  # noqa: E402

AGENT_FILE = str(ROOT / "agent.py")
CODE_SUFFIXES = {".py", ".pyc", ".pyd", ".so", ".dll", ".dylib"}
ALLOWED = {ROOT / "catalogue.csv", ROOT / "model" / "hazard.json", ROOT / "model" / "labels.json",
           ROOT / "model" / "vocab.txt", ROOT / "model" / "spm_vocab.json",
           ROOT / "model" / "slot_model.int8.onnx"}

with open(ROOT / "dev.jsonl", encoding="utf-8") as fh:
    DEV = [json.loads(line) for line in fh if line.strip()]

_opened = []          # files opened while an agent.py frame is on the stack
_recording = [False]


def _audit(event, args):
    if event != "open" or not _recording[0] or not args or not isinstance(args[0], (str, bytes, Path)):
        return
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_filename == AGENT_FILE:
            path = Path(args[0].decode() if isinstance(args[0], bytes) else str(args[0]))
            if path.suffix not in CODE_SUFFIXES:   # importing optional packages is not a data read
                _opened.append(path)
            return
        frame = frame.f_back


sys.addaudithook(_audit)


class RecordingTools(evaluate.Tools):
    """evaluate.Tools that also remembers every product id it returned."""

    def __init__(self):
        super().__init__()
        self.returned = set()

    def search(self, query="", filters=None, k=10):
        hits = super().search(query, filters, k)
        self.returned.update(h["product_id"] for h in hits)
        return hits


class Compliance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # count every call to search.search, including any that might bypass Tools
        cls.direct_calls = [0]
        original = search_module.search

        def counting(*a, **kw):
            cls.direct_calls[0] += 1
            return original(*a, **kw)
        evaluate.search = counting          # the name Tools.search uses
        search_module.search = counting     # any direct import path

        _recording[0] = True
        try:
            cls.tools = RecordingTools()
            cls.agent = agent_module.Agent(cls.tools)
            cls.commits, cls.finals, cls.searches = [], [], 0
            for r in DEV:
                cls.tools.searches = 0
                cls.agent.start(r["id"])
                for w in r["words"]:
                    out = cls.agent.observe(w) or {}
                    if out.get("commit"):
                        cls.commits.append(out["commit"])
                cls.finals.append(cls.agent.finish())
                cls.searches += cls.tools.searches
        finally:
            _recording[0] = False
            evaluate.search = original
            search_module.search = original

    def test_runtime_files(self):
        opened = {p.resolve() for p in _opened}
        self.assertTrue(opened, "audit hook saw no file access at all")
        self.assertTrue(opened <= {p.resolve() for p in ALLOWED}, f"unexpected files: {opened - ALLOWED}")
        for p in opened:
            self.assertNotIn(p.suffix, (".jsonl",), f"agent opened request data: {p}")

    def test_product_ids_come_from_search(self):
        for pid in self.commits + self.finals:
            self.assertIn(pid, self.tools.returned, f"{pid} was not returned by tools.search")

    def test_no_uncounted_search(self):
        self.assertEqual(self.direct_calls[0], self.searches, "a search bypassed tools.search")
        src = Path(AGENT_FILE).read_text(encoding="utf-8")
        self.assertNotRegex(src, r"^\s*(import search|from search import)", "agent imports search.py")
        calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr in ("search", "record_search")]
        self.assertEqual(len(calls), 1, "exactly one search call site expected (Agent._lookup)")
        self.assertEqual(ast.unparse(calls[0].func) if hasattr(ast, "unparse") else "self.tools.search",
                         "self.tools.search")

    def test_no_product_data_in_source(self):
        src = Path(AGENT_FILE).read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\bP\d{4}\b", src), "hard-coded product id")
        cat_src = inspect.getsource(agent_module.Catalogue)
        for field in ("product_id", "price", "title", "description"):
            self.assertNotIn(f'"{field}"', cat_src, f"Catalogue reads the {field} column")
        cat = self.agent.cat
        self.assertEqual(set(vars(cat)), {"combos", "brands", "colours", "categories", "sizes_by_cat", "sizeless"})
        self.assertTrue(all(len(c) == 4 for c in cat.combos), "combos must be (category, colour, size, brand)")

    def test_dev_score(self):
        results, _ = evaluate.run(agent_module.Agent, DEV)
        s = evaluate.summarise(results)
        self.assertGreaterEqual(round(s["score"], 1), 45.1)
        self.assertEqual(s["wrong_commits"], 0)
        self.assertEqual(round(s["searches"], 2), 1.00)
        self.assertEqual(s["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
