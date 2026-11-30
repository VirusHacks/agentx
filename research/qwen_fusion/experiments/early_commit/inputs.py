"""Read original research splits without changing/extracting the archive."""
import hashlib
import json
import random
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'artifacts/inputs/agentx_notebook14_final_inputs.zip'
RUNTIME=ROOT/'runtime'
STARTER=ROOT/'evaluation/starter/ps1-anticipatory-commerce'
DIAGNOSTIC=('public_dev','synthetic_test','synthetic_stress','robustness_256','paired_64','prospective_64')

def rows(raw):return [json.loads(x) for x in raw.decode('utf-8-sig').splitlines() if x.strip()]
def read(path):return rows(Path(path).read_bytes())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n')
def jsonl(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(x,ensure_ascii=False,default=lambda a:a.item() if hasattr(a,'item') else str(a))+'\n' for x in value))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def runtime_hashes():return {str(p.relative_to(ROOT)):digest(p) for folder in (RUNTIME,ROOT/'fallback',STARTER) for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts}

def load():
    with zipfile.ZipFile(ARCHIVE) as z:
        get=lambda p:rows(z.read(p))
        train=get('synthetic/train.jsonl'); ids=[r['id'] for r in train]
        rng=random.Random(42);rng.shuffle(ids);risk=set(ids[:200])
        cal=get('synthetic/calibration.jsonl');rng.shuffle(cal);mid=len(cal)//2
        parts={'risk_fit':[r for r in train if r['id'] in risk],'calibration_fit':cal[:mid],'policy_select':cal[mid:],'validation':get('synthetic/validation.jsonl'),
               'public_dev':get('starter/dev.jsonl'),'synthetic_test':get('synthetic/test.jsonl'),'synthetic_stress':get('synthetic/stress.jsonl'),
               'robustness_256':get('fresh/core.jsonl'),'paired_64':get('fresh/paired.jsonl')}
        cache={}
        for name,requests in parts.items():
            shard={'robustness_256':'fresh_core','paired_64':'fresh_paired'}.get(name,name)
            predictions=sorted(get(f'shards/{shard}.0.jsonl')+get(f'shards/{shard}.1.jsonl'),key=lambda r:r['index'])
            if [(r['index'],r['id']) for r in predictions]!=list(enumerate(r['id'] for r in requests)):
                raise ValueError('Shard/request alignment failed: '+name)
            cache[name]=[r['prediction']['final'] for r in predictions]
    parts['prospective_64']=read(ROOT/'evaluation/final_report/prospective64.jsonl')
    groups=[{r.get('parent_id',r['id']) for r in p} for p in parts.values()]
    if sum(map(len,groups))!=len(set.union(*groups)):raise ValueError('Overlapping request IDs')
    texts=[{tuple(r['words']) for r in p} for p in parts.values()]
    if any(a&b for i,a in enumerate(texts) for b in texts[i+1:]):raise ValueError('Exact text overlap across splits')
    return parts,cache
