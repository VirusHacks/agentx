"""Official scoring across research datasets; live, CPU, or explicit cached replay."""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from functools import lru_cache
from inputs import ROOT,RUNTIME,STARTER,DIAGNOSTIC,load,read,write,jsonl,runtime_hashes
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path[:0]=[str(RUNTIME),str(STARTER)]
import numpy as np
import joblib
import torch
from threadpoolctl import threadpool_limits
from final_agent import Core,HybridAgent,LiveQwen
import evaluate
import slm11
from policy import PredictionCache,make_agent_class

torch.set_num_threads(1)
EventAgent=make_agent_class()
DEFAULT_POLICIES={'wait':{'mode':'wait'},'single_safe':{'mode':'risk','pre':.5,'post':.95},
                  'reconsider_safe':{'mode':'event','pre':.5,'post':.95,'max_searches':2,'interval':2}}

class MemoCore(Core):
    """Evaluator acceleration: pure prefix-keyed memoization, not a live asset."""
    def __init__(self):
        super().__init__(RUNTIME)
        self.memo={}
        original_pre=self.engine.pre
        self.pre_memo={}
        def pre(s):
            key=tuple(s['words'])
            if key not in self.pre_memo:self.pre_memo[key]=original_pre(s)
            return self.pre_memo[key]
        self.engine.pre=pre
    def state(self,w):
        key=tuple(w)
        if key not in self.memo:self.memo[key]=super().state(list(w))
        return self.memo[key]
    def clear(self):self.memo.clear();self.pre_memo.clear()


def cached_predictions(requests,predictions,core):
    cache=PredictionCache()
    for r,p in zip(requests,predictions):
        parsed=slm11.strict_parse(p['raw'],core.schema)
        if any(parsed[k]!=p[k] for k in parsed):raise ValueError('Prediction strict-parse mismatch: '+r['id'])
        cache.add(r['words'],parsed)
    if len(requests)!=len(predictions):raise ValueError('Prediction count mismatch')
    return cache


def run_policy(core,models,requests,predictions,early,backend='replay',archived=None,live_predict=None):
    if backend=='replay' and predictions is None and archived is None:
        raise ValueError('Replay requires predictions or explicitly archived final outcomes')
    predict=cached_predictions(requests,predictions,core) if predictions is not None and backend=='replay' else live_predict or LiveQwen(RUNTIME)
    historical={tuple(r['words']):old for r,old in zip(requests,archived)} if archived else None
    if archived:
        if len(requests)!=len(archived) or any(r['id']!=o['id'] or r['target']!=o['target'] or len(r['words'])!=o['words'] for r,o in zip(requests,archived)):
            raise ValueError('Archived final outcomes are misaligned')
    observations=[]
    cls=EventAgent if early['mode']=='event' else HybridAgent
    cfg={'route':'symbolic' if backend=='cpu' else 'q_union_s','early':early}
    class Measured(cls):
        def __init__(self,tools):
            super().__init__(tools,RUNTIME,cfg,core=core,predict=predict,models=models)
        def start(self,request_id):
            super().start(request_id)
            self.measure={'id':request_id,'decisions':[],'finish_seconds':0.}
            observations.append(self.measure)
        def finish(self):
            t0=time.perf_counter()
            if historical is not None and backend=='replay':
                # No raw Qwen prediction exists for prospective64. Preserve the
                # archived final answer and count its searches in addition to
                # every actual early search. No cache reuse or fake Qwen output.
                old=historical[tuple(self.words)]
                self.tools.record_search(old['searches'])
                result=old['final']
            else:result=super().finish()
            self.measure['finish_seconds']=time.perf_counter()-t0
            self.measure['decisions']=getattr(self,'decisions',[])
            self.measure['early_searches']=getattr(getattr(self,'gate',None),'searches',None)
            return result
    t0=time.perf_counter()
    results,latencies=evaluate.run(Measured,requests)
    s=evaluate.summarise(results)
    s.update(wall_seconds=time.perf_counter()-t0,positive_early_requests=sum(r['early_share']>0 for r in results),
             timing_evidence='memoized evaluator timings; not deployment latency' if isinstance(core,MemoCore) else 'unmemoized runtime timings',
             observe_p95_ms=float(np.percentile(latencies,95)*1000),finish_p50_seconds=float(np.median([r['finish_seconds'] for r in observations])),
             evidence='archived final outcomes; early searches additive, no final-cache reuse' if historical and backend=='replay' else 'cached Qwen final predictions with live CPU parser/retrieval' if backend=='replay' else 'live Qwen GPU' if backend=='live' else 'live symbolic CPU final route')
    return results,s,observations


def save_run(out,dataset,name,requests,results,summary,observations):
    jsonl(out/'logs'/name/(dataset+'.jsonl'),results)
    jsonl(out/'diagnostics'/name/(dataset+'.jsonl'),observations)
    by_id={r['id']:r for r in requests}
    jsonl(out/'failures'/name/(dataset+'.jsonl'),[{'text':' '.join(by_id[r['id']]['words']),**r} for r in results if not r['correct'] or r['wrong_commits']])
    families=[]
    for family in sorted({r.get('family','all') for r in requests}):
        selected=[r for r in results if by_id[r['id']].get('family','all')==family]
        families.append({'family':family,**evaluate.summarise(selected)})
    write(out/'families'/name/(dataset+'.json'),families)
    print(f"{dataset:18} {name:24} acc={summary['accuracy']:.3%} score={summary['score']:.3f} wrong={summary['wrong_commits']} early={summary['positive_early_requests']} searches={summary['searches']:.3f}",flush=True)


def historical_for(name):
    if name=='prospective_64':return read(ROOT/'evaluation/final_report/live_prospective/results.jsonl')
    return None


def reference_for(name):
    name={'robustness_256':'fresh_core','paired_64':'fresh_paired'}.get(name,name)
    return read(ROOT/'evaluation/final_report'/f'{name}_selected.jsonl') if name!='prospective_64' else historical_for(name)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--backend',choices=['replay','cpu','live'],default='replay')
    ap.add_argument('--datasets',nargs='+',default=list(DIAGNOSTIC))
    ap.add_argument('--policies',type=Path)
    ap.add_argument('--models',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    if args.limit is not None and args.limit<1:ap.error('--limit must be positive')
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    before=runtime_hashes();parts,cache=load();core=MemoCore() if args.backend=='replay' else Core(RUNTIME)
    live_predict=LiveQwen(RUNTIME) if args.backend=='live' else None
    policies=json.loads(args.policies.read_text()) if args.policies else DEFAULT_POLICIES
    models=joblib.load(args.models or RUNTIME/'controllers.joblib')
    all_summary=[]
    with threadpool_limits(limits=1):
        for dataset in args.datasets:
            if isinstance(core,MemoCore):core.clear()
            requests=parts[dataset][:args.limit]
            predictions=cache.get(dataset)
            if predictions is not None:predictions=predictions[:args.limit]
            archived=historical_for(dataset)
            if archived:archived=archived[:args.limit]
            for name,early in policies.items():
                results,s,obs=run_policy(core,models,requests,predictions,early,args.backend,archived,live_predict)
                save_run(out,dataset,name,requests,results,s,obs)
                all_summary.append({'dataset':dataset,'policy':name,**s})
                write(out/'summary.json',all_summary)
    after=runtime_hashes()
    if before!=after:raise RuntimeError('Frozen files changed')
    write(out/'manifest.json',{'backend':args.backend,'policies':policies,'models':str(args.models or RUNTIME/'controllers.joblib'),'runtime_hashes':before,'unchanged':True,'limit':args.limit,'warning':'All existing datasets are research diagnostics, not untouched hidden-test evidence. Replay latency excludes Qwen inference.'})

if __name__=='__main__':main()
