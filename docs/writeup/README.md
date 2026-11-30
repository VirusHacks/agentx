# AgentX technical write-up

[Three-page PDF](../AgentX-Technical-Writeup.pdf) · [Project repository](https://github.com/VirusHacks/agentx)

1. Updated CPU architecture: language rules, multilingual E5, EV/UCB commitment, counted search and independent final verification.
2. All 12 datasets before and after, final-error and wrong-commit comparisons, and fresh-data observations.
3. Model roles, current E5 reader ablation, test coverage, operating limits and evidence references.

## Rebuild and review

```bash
.venv/bin/python docs/writeup/build_figures.py
PYTHONPATH=tmp/pdf-tools python3 docs/writeup/build_pdf.py
PYTHONPATH=tmp/pdf-tools python3 docs/writeup/verify_pdf.py
```

The project virtualenv supplies Matplotlib/NumPy. ReportLab and PyMuPDF are installed under `tmp/pdf-tools` (install with `python3 -m pip install --target tmp/pdf-tools reportlab pymupdf` if needed). Arial is used on macOS, Helvetica elsewhere. Inspect all three rendered pages in `tmp/pdfs` after changes; font substitution can affect pagination.

## Evidence and interpretation

- Current results: `evaluation/final_evaluation/summary.json`. The plot builder checks each reader, stdlib and baseline summary against its saved per-request logs.
- Previous results: `evidence/before-summary.json`, captured from the committed evaluation. `before-provenance.json` records the exact revision and source path. This historical snapshot remains fixed when current results change.
- Exact chart values and source/log hashes: `assets/plot-data.json`. Each plot has an editable SVG and a print-resolution PNG.
- Current runtime: `agent.py`, `model/`, `docs/ARCHITECTURE.md`; training: `train/sagemaker/train_e5_distill.py`. The report manifest records their hashes.
- Tests: `.venv/bin/python -m unittest discover -s tests -v` passed all 10 methods with no skips. `evidence/test-record.json` records the result and code/model hashes. The adversarial tests include 18 language examples plus search-budget checks; these are curated regression coverage, not population-level zero-shot accuracy.
- Latency (0.21 ms/word; 7.8 ms/E5 invocation) is reported in the project README, not freshly benchmarked for this PDF. Full end-to-end latency is not claimed.
- Model sizes use binary units: ONNX 67,663,298 bytes = 64.5 MiB; hazard JSON 116,640 bytes = 114 KiB.
- The new hazard artifact documents 20,000 training replays and 6,000 calibration requests. The old 51,700-prefix count is not reused for the retrained model.
- Public dev: 45.2530 score, 151 early requests, 8.766% mean early share, 301/300 searches (1.003, not exactly 1).
- Research sets: 1,234/1,234 correct, zero wrong commits. Fresh wording: 898/900 correct, average score 41.5928, zero wrong commits. Fresh total: 9,896/9,900 correct.
- Fresh synthetic has two wrong final answers versus one before, and 12 wrong early commits versus 11. All 12 early failures recovered at finish(). The report retains these trade-offs.
- The E5-on/off comparison holds the current parser and EV/UCB configuration fixed. On wording 01 the gain is 2.67 accuracy points and 1.0667 score points, rounded to 1.07. The historical before/after comparison cannot isolate the effect of UCB, parser changes, or distillation individually.
- Fresh suffixes are random seeds. Development data informed tuning. Endpoint escalation and real-user voice performance are not evaluated here.

## Architecture asset

`assets/architecture-isometric-v2.png` is the selected 1672 × 941 illustration, generated with the built-in image generation tool. The exact prompt is `architecture-isometric-v2-prompt.txt`. It uses the earlier isometric image as an edit reference, with updated E5, SageMaker, EV/UCB and optional Qwen paths. Native embedding is approximately 234 dpi; there is no artificial upscaling. Previous concepts are retained only under ignored `_archive/writeup-drafts/`.

The image separates offline Qwen-to-E5 training, CPU slot support and commitment, and optional finish-only endpoint escalation. Default evaluation has no Qwen endpoint and no early prefetch. When explicitly enabled, prefetch still uses the same counted retrieval boundary. Hard guards cannot be bypassed by E5 or the risk model.

## Outputs

- `docs/AgentX-Technical-Writeup.pdf`: three-page shareable report with clickable repository links.
- `docs/writeup/build-manifest.json`: source hashes, aggregate checks and layout bounds.
- `docs/writeup/verification.json`: section, link, resolution and margin checks plus render locations.
- `docs/writeup/assets/`: architecture and current figure PNG/SVGs; only the current architecture and figure assets are included.

Credits: starter kit by the organisers; development assistance from Claude; report assistance from Codex; layout references from sibling Forge and Aura PDFs. This report revision changes documentation and visuals, not runtime, model weights or SageMaker infrastructure.

## Publishing boundary

The final PDF lives in `docs/`; reproducible sources, current assets and evidence live in `docs/writeup/`. Local `output/`, `tmp/`, `backups/` and `_archive/` are ignored. Superseded diagram concepts, old plots, render previews and temporary dependencies are not published.
