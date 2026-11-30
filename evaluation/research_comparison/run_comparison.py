"""Evaluate this checkout against the bundled research benchmarks.

Run from the repository root:
  python -B evaluation/research_comparison/run_comparison.py

Uses the official evaluator and frozen comparison settings (lambda=2.75,
floor=0.05). Outputs go to runs/latest unless --output is supplied. Labels and
historical Qwen outputs stay in the evaluator; the agent receives only the
request ID and streaming words. No archive or Qwen runtime is required.
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[2]
BUNDLE = Path(__file__).resolve().parent
OUT = BUNDLE / "runs" / "latest"
sys.path.insert(0, str(AGENT_ROOT))
import agent
import evaluate
import search

# Declared before scoring; no threshold tuning on these benchmarks.
CONFIGS = {
    "claude_current": {"COMMIT": True, "USE_MODEL": True, "POLICY": "ev"},
    "claude_no_reader": {"COMMIT": True, "USE_MODEL": False, "POLICY": "ev"},
    "claude_wait_reader": {"COMMIT": False, "USE_MODEL": True, "POLICY": "ev"},
    "claude_wait_rules": {"COMMIT": False, "USE_MODEL": False, "POLICY": "ev"},
    "claude_rule_commits": {"COMMIT": True, "USE_MODEL": True, "POLICY": "rules"},
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(data):
    return [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def fingerprints():
    names = ["agent.py", "evaluate.py", "search.py", "catalogue.csv", "dev.jsonl", "outputs/dev_results.jsonl",
             "model/hazard.json", "model/slot_model.int8.onnx", "model/labels.json", "model/vocab.txt"]
    return {name: sha((AGENT_ROOT / name).read_bytes()) for name in names}


def summarise(rows):
    s = evaluate.summarise(rows)
    s["final_correct_count"] = sum(r["correct"] for r in rows)
    s["early_request_count"] = sum(r["early_share"] > 0 for r in rows)
    s["score_components"] = {
        "final_accuracy": 40 * s["accuracy"],
        "earliness_bonus": 60 * s["early_share"],
        "wrong_commit_penalty": -100 * s["wrong_commits"] / len(rows),
        "extra_search_penalty": -2 * statistics.mean(min(r["wasted"], 10) for r in rows),
    }
    if not math.isclose(sum(s["score_components"].values()), s["score"], abs_tol=1e-8):
        raise ValueError("Score decomposition mismatch")
    return s


def configuration_class(config, diagnostics):
    class MeasuredAgent(agent.Agent):
        EV_LAMBDA = 2.75
        EV_OPEN_FLOOR = 0.05

        def __init__(self, tools):
            super().__init__(tools)
            if self.USE_MODEL and self.model is None:
                raise RuntimeError("MiniLM requested but unavailable: refusing silent fallback")
            if self.POLICY == "ev" and self.hazard is None:
                raise RuntimeError("Hazard model unavailable")
            if self.model is not None:
                predict = self.model.predict

                def measured_predict(words):
                    cache_miss = " ".join(words) not in self.model.cache
                    result = predict(words)
                    self.measure["reader_invocations"] += int(cache_miss)
                    return result
                self.model.predict = measured_predict

        def start(self, request_id):
            super().start(request_id)
            self.measure = {"id": request_id, "reader_invocations": 0, "commit_details": []}
            # Agent.__init__ calls start(None) once before any real request.
            if request_id is not None:
                diagnostics.append(self.measure)

        def observe(self, word):
            out = super().observe(word)
            if out and out.get("commit"):
                self.measure["commit_details"].append({
                    "word": len(self.words), "prefix": " ".join(self.words),
                    "product_id": out["commit"], "confidence": out.get("confidence"),
                    "risk_p": self.last_p, "filters": out.get("filters"),
                    "closer": self.state["closer"], "twist": self.state["twist"],
                })
            return out

        def _merge(self, state, at_finish=False):
            merged = super()._merge(state, at_finish)
            if at_finish:
                self.measure["final_merged_slots"] = dict(merged)
            return merged

        def _lookup(self, filters):
            self.measure["last_search_filters"] = dict(filters)
            return super()._lookup(filters)

        def finish(self):
            t0 = time.perf_counter()
            final = super().finish()
            self.measure["finish_ms"] = 1000 * (time.perf_counter() - t0)
            self.measure["final_rule_slots"] = dict(self.state["slots"])
            keys = ("unknown", "fuzzy", "cat_guess", "conflict", "unresolved", "hard_pending",
                    "closer", "twist", "slot_after_closer")
            self.measure["final_flags"] = {k: self.state[k] for k in keys}
            return final
    for key, value in config.items():
        setattr(MeasuredAgent, key, value)
    return MeasuredAgent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    global OUT
    ap.add_argument("--output", type=Path, default=OUT,
                    help="New output directory; must not already exist")
    args = ap.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=False)
    import numpy
    import onnxruntime
    before = fingerprints()
    provenance = json.loads((BUNDLE / "baseline" / "manifest.json").read_text())
    checksums = json.loads((BUNDLE / "checksums.json").read_text())
    for relative, expected in checksums.items():
        if sha((BUNDLE / relative).read_bytes()) != expected:
            raise ValueError("Bundled benchmark changed: " + relative)
    # Changes to the candidate agent/models are expected; scoring and catalogue
    # must stay identical to the saved benchmark for a meaningful comparison.
    for filename in ("evaluate.py", "search.py", "catalogue.csv", "dev.jsonl"):
        if before[filename] != provenance["agent_files_before"][filename]:
            raise ValueError("Official benchmark file changed: " + filename)
    manifest = {"source_archive_sha256": provenance["archive_sha256"],
                "python": sys.version, "platform": platform.platform(),
                "packages": {"numpy": numpy.__version__, "onnxruntime": onnxruntime.__version__},
                "agent_files_before": before, "configs": CONFIGS, "lambda": 2.75, "floor": 0.05,
                "datasets": {}, "historical_qwen_is_not_a_new_live_run": True}
    all_data, references = {}, {}
    for name, metadata in provenance["datasets"].items():
        raw = (BUNDLE / "datasets" / (name + ".jsonl")).read_bytes()
        if sha(raw) != metadata["source_sha256"]:
            raise ValueError("Dataset differs from original archive: " + name)
        reqs = read_rows(raw)
        old = read_rows((BUNDLE / "historical" / (name + ".jsonl")).read_bytes())
        old_by_id = {r["id"]: r for r in old}
        if len({r["id"] for r in reqs}) != len(reqs) or len(old_by_id) != len(old):
            raise ValueError("Duplicate request IDs: " + name)
        if {r["id"] for r in reqs} != set(old_by_id):
            raise ValueError("Reference IDs do not match: " + name)
        wrong_gold_top, rescored = [], []
        for r in reqs:
            prior = old_by_id[r["id"]]
            if not isinstance(r["words"], list) or not r["words"]:
                raise ValueError("Not a word-level input: " + r["id"])
            if prior["target"] != r["target"] or prior["words"] != len(r["words"]):
                raise ValueError("Reference target or length mismatch: " + r["id"])
            hit = search.search("", r["filters"], k=1)
            if not hit or hit[0]["product_id"] != r["target"]:
                wrong_gold_top.append(r["id"])
            result = evaluate.score_one(r, prior["commits"], prior["final"], prior["searches"], prior.get("filters_reported"))
            if not math.isclose(result["score"], prior["score"], abs_tol=1e-9):
                raise ValueError("Historical score does not reproduce: " + r["id"])
            rescored.append(result)
        manifest["datasets"][name] = {**metadata, "gold_cheapest_mismatches": wrong_gold_top}
        all_data[name], references[name] = reqs, rescored
    text_sets = {k: {tuple(r["words"]) for r in v} for k, v in all_data.items()}
    manifest["cross_dataset_exact_overlap"] = {
        a + " / " + b: len(text_sets[a] & text_sets[b])
        for i, a in enumerate(text_sets) for b in list(text_sets)[i + 1:]
    }
    write_json(OUT / "manifest.json", manifest)
    summaries, failures, family_rows, comparisons = [], [], [], []
    for name, reqs in all_data.items():
        old = references[name]
        old_by_id = {r["id"]: r for r in old}
        summaries.append({"dataset": name, "config": "prior_qwen_recorded", **summarise(old)})
        for config_name in ["official_baseline", *CONFIGS]:
            details = []
            cls = evaluate.BaselineAgent if config_name == "official_baseline" else configuration_class(CONFIGS[config_name], details)
            t0 = time.perf_counter()
            results, latencies = evaluate.run(cls, reqs)
            detail_by_id = {d["id"]: d for d in details}
            if config_name != "official_baseline" and (
                len(details) != len(reqs) or set(detail_by_id) != {r["id"] for r in reqs}
            ):
                raise ValueError("Diagnostics do not align with request IDs")
            summary = {"dataset": name, "config": config_name, **summarise(results),
                       "wall_seconds": time.perf_counter() - t0,
                       "observe_mean_ms": 1000 * statistics.mean(latencies),
                       "reader_invocations": sum(d["reader_invocations"] for d in details)}
            summaries.append(summary)
            print(f"{name:18} {config_name:21} n={len(reqs):3} acc={summary['accuracy']:.4f} "
                  f"score={summary['score']:.3f} wrong={summary['wrong_commits']:3} "
                  f"searches={summary['searches']:.3f} seconds={summary['wall_seconds']:.1f}", flush=True)
            write_jsonl(OUT / "logs" / config_name / (name + ".jsonl"), results)
            if details:
                write_jsonl(OUT / "diagnostics" / config_name / (name + ".jsonl"), details)
            for family in sorted({r.get("family", "all") for r in reqs}):
                positions = [i for i, r in enumerate(reqs) if r.get("family", "all") == family]
                family_rows.append({"dataset": name, "config": config_name, "family": family,
                                    **summarise([results[i] for i in positions])})
            counts = Counter()
            for i, (request, result) in enumerate(zip(reqs, results)):
                prior = old_by_id[request["id"]]
                key = ("claude_right" if result["correct"] else "claude_wrong") + "_" + ("prior_right" if prior["correct"] else "prior_wrong")
                counts[key] += 1
                if not result["correct"] or result["wrong_commits"]:
                    failures.append({"dataset": name, "config": config_name, "text": " ".join(request["words"]),
                                     "family": request.get("family", "all"), **result,
                                     "prior_final": prior["final"], "prior_correct": prior["correct"],
                                     "diagnostic": detail_by_id.get(request["id"])})
            comparisons.append({"dataset": name, "config": config_name, **dict(counts)})
            write_json(OUT / "summary.json", summaries)
    for name, reqs in all_data.items():
        for family in sorted({r.get("family", "all") for r in reqs}):
            positions = [i for i, r in enumerate(reqs) if r.get("family", "all") == family]
            family_rows.append({"dataset": name, "config": "prior_qwen_recorded", "family": family,
                                **summarise([references[name][i] for i in positions])})
    after = fingerprints()
    if before != after:
        raise RuntimeError("An original agent, model, data or harness file changed")
    manifest["agent_files_after"] = after
    manifest["original_files_unchanged"] = True
    write_json(OUT / "manifest.json", manifest)
    write_json(OUT / "family_metrics.json", family_rows)
    write_json(OUT / "paired_comparison.json", comparisons)
    write_jsonl(OUT / "failures.jsonl", failures)
    lines = ["Claude agent on prior research datasets", "",
             "All Claude and official-baseline rows are fresh CPU runs of the unmodified official evaluator.",
             "prior_qwen_recorded rows are historical finals/commits re-scored with this evaluator, not new GPU runs.",
             "Dataset IDs, targets, word counts, catalogue records and official source files were checked.",
             "Original agent/model/harness/data/results files are unchanged. No tuning was performed.",
             "MiniLM was required for reader-enabled rows; silent fallback was forbidden.", "",
             f"Python: {platform.python_version()}; NumPy: {numpy.__version__}; ONNX Runtime: {onnxruntime.__version__}", "",
             "dataset              configuration          n   accuracy   score     wrong  searches  early_share"]
    for s in summaries:
        lines.append(f"{s['dataset']:20} {s['config']:22} {s['requests']:3} {s['accuracy']:9.3%} "
                     f"{s['score']:8.3f} {s['wrong_commits']:7} {s['searches']:9.3f} {s['early_share']:11.3%}")
    lines += ["", "Interpretation limits:",
              "These are internal benchmarks, some previously inspected in earlier research. They are not the organizer's hidden set.",
              "The synthetic datasets and the 64 controlled requests are template-based, not independent samples of real shoppers.",
              "Latency is local CPU instrumentation, not a like-for-like comparison with the historical T4 runtime.",
              "Gold earliest annotations are retrospective references; scoring uses actual commit positions.",
              "See failures.jsonl, diagnostics/, family_metrics.json, paired_comparison.json and manifest.json for evidence."]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved", OUT / "report.txt", flush=True)


if __name__ == "__main__":
    main()
