# Packaging verification

- Verified all 36 original GPU runtime files byte-for-byte against the uploaded archive.
- All nine adapter manifest SHA-256 hashes matched. Runtime and fallback Python syntax checked.
- No CSV, JSONL, notebook, ZIP or shard files in runtime or fallback directories. Offline training/evaluation helper functions remain in source, but the frozen agent does not call them to resolve requests.
- Recomputed uploaded live public score from the 300 per-request rows: 40.00, 300 correct.
- Ran the CPU fallback through the official evaluator on all 300 requests from this repository layout: 40.00, 300 correct, one search/request. See `evaluation/package_audit/`.
- Tested the demo with a catalogue-valid query: P0003, one search.
- Checked plaintext source/notebook/log files against common credential patterns; no matches. This is not a comprehensive secret or licensing audit.
- GPU inference was not repeated during packaging; the existing live Kaggle evidence is included.
- scikit-learn emitted a version warning for a FeatureHasher checkpoint created with 1.6.1 and loaded with 1.8.0. The tested fallback succeeded; dependency migration is not silently performed.
- Large adapter tensor file (126.06 MiB) is covered by Git LFS.
