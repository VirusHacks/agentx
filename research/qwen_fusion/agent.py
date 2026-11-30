"""Convenience entry point for the frozen runtime. Official evaluator provides search/evaluate modules."""
from pathlib import Path
import sys
_runtime = Path(__file__).resolve().parent / "runtime"
sys.path.insert(0, str(_runtime))
from final_agent import Agent
