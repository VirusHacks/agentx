"""Check frozen runtime integrity without loading Qwen or benchmark data."""
from pathlib import Path
import ast, hashlib, json, sys
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'runtime'
manifest=json.loads((RUNTIME/'adapter_manifest.json').read_text())
for name, expected in manifest.items():
    path=RUNTIME/'adapter'/name
    assert path.is_file(), f'Missing adapter file: {path}'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==expected, f'Hash mismatch: {name} (did you run git lfs pull?)'
for name in ('agent.py','selection.json','schema.json','controllers.joblib','qwen_config.json','requirements.txt'):
    assert (RUNTIME/name).is_file(), name
for directory in (RUNTIME,ROOT/'fallback'):
    for f in directory.rglob('*.py'):
        ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
    forbidden=[f for f in directory.rglob('*') if f.is_file() and (f.suffix in ('.csv','.jsonl','.ipynb','.zip') or 'shard' in f.name.lower())]
    assert not forbidden, forbidden
print(f'PASS: {len(manifest)} adapter files verified; runtime and fallback syntax and file separation checked.')
