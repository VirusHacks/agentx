"""Evaluate frozen benchmarks using frozen 08B agents. No fitting or selection."""
import os,sys,json,hashlib,zipfile,time,collections,statistics,math
from pathlib import Path
import pandas as pd, numpy as np, joblib
ROOT=Path(os.environ.get('AGENTX_ROOT','/mnt/data'));WORK=ROOT/'agentx_generalization_work';OUT=ROOT/'agentx_generalization_outputs'
manifest=json.loads((OUT/'frozen_manifest.json').read_text())
for name,h in manifest['sha256'].items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==h
with zipfile.ZipFile(ROOT/'agentx_counterfactual_outputs.zip') as z:z.extractall(WORK/'cf')
sys.path.insert(0,str(WORK/'cf'))
# Exact original implementation; imports prior frozen checkpoints and data dependencies.
import experiment as cf
from closure import simulate as closure_sim
from evaluate import BaselineAgent,run,Tools,summarise,score_one
from functools import lru_cache
rows={name:cf.read(OUT/f'{name}.jsonl') for name in ('core','paired')};cfg=json.loads((WORK/'cf'/'selected_policy.json').read_text());closure=json.loads((WORK/'cf'/'closure_selection.json').read_text())['config'];models=joblib.load(WORK/'cf'/'counterfactual_models.joblib')
@lru_cache(maxsize=50000)
def cached(name,key):
 X=models['vr' if name in ('risk','gain') else 'v'].transform([dict(key)]);return float(models[name].predict_proba(X)[0,1]) if name=='risk' else float(models[name].predict(X)[0])
def predict(name,d):return cached(name,tuple(sorted(d.items())))
metrics=[];groups=[];slotmetrics=[];pairmetrics=[];errors=[];audits=[];all_results={};keys=('category','colour','size','brand','max_price')
for split,reqs in rows.items():
 states=cf.states_for(reqs,split);print('states done',split,flush=True)
 # Prefix metrics are measured against completed-span annotation, not a human judgement of when a word first becomes interpretable.
 for reader,label in [('symbolic_filters','symbolic'),('filters','learned')]:
  for k in keys+('joint',):
   fn=lambda x,y:all(x.get(a)==y.get(a) for a in keys) if k=='joint' else x.get(k)==y.get(k)
   vals=[[fn(s[reader],tr['observed_filters']) for s,tr in zip(ss,r['trace'])] for r,ss in zip(reqs,states)]
   slotmetrics.append(dict(split=split,reader=label,slot=k,final_accuracy=np.mean([v[-1] for v in vals]),request_weighted_prefix_accuracy=np.mean([np.mean(v) for v in vals])))
 results={}
 results['official_baseline']=run(BaselineAgent,reqs)[0]
 for name,mode in [('symbolic_final','symbolic'),('integrated_final','original'),('joint_final',cfg['mode'])]:results[name]=[cf.baseline(r,ss,mode) for r,ss in zip(reqs,states)]
 results['counterfactual_anticipatory']=[cf.policy_run(r,ss,cfg['mode'],cfg['best_anticipatory'],predict) for r,ss in zip(reqs,states)]
 results['agreement_closure']=[closure_sim(r,ss,closure) for r,ss in zip(reqs,states)]
 all_results[split]=results
 for name,z in results.items():
  metrics.append(dict(split=split,policy=name,**summarise(z)))
  for fam in sorted(set(r['family'] for r in reqs)):
   idx=[i for i,r in enumerate(reqs) if r['family']==fam];groups.append(dict(split=split,family=fam,policy=name,**summarise([z[i] for i in idx])))
  for r,s in zip(reqs,z):
   if not s['correct'] or s['wrong_commits']:
    errors.append(dict(split=split,policy=name,id=r['id'],family=r['family'],text=r['text'],target=r['target'],final=s['final'],wrong_commits=s['wrong_commits'],gold=json.dumps(r['filters']),predicted=json.dumps(s['filters_reported']),score=s['score']))
  (OUT/f'{split}_{name}_results.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in z));print(split,name,round(metrics[-1]['accuracy'],4),round(metrics[-1]['score'],3),metrics[-1]['wrong_commits'],flush=True)
 if split=='paired':
  for name,z in results.items():
   n=both=pre=wrongpre=0
   for i in range(0,len(reqs),2):
    a,b=reqs[i:i+2];x,y=z[i:i+2];assert a['pair_id']==b['pair_id'] and a['target']!=b['target'];n+=1;both+=x['correct'] and y['correct'];p=a['shared_prefix_words'];cx=[c for t,c in x['commits'] if t<=p];cy=[c for t,c in y['commits'] if t<=p];assert cx==cy,(name,a['pair_id'],cx,cy);pre+=bool(cx);wrongpre+=sum(c!=a['target'] for c in cx)+sum(c!=b['target'] for c in cy)
   pairmetrics.append(dict(policy=name,pairs=n,both_final_correct=both,pairs_with_predivergence_commit=pre,wrong_predivergence_commits=wrongpre))
 # Frozen final agent live parity on all requests, counted via official harness.
 class Live:
  def __init__(self,tools):self.tools=tools
  def start(self,id):self.words=[];self.ca=cf.Cache(self.tools);self.s=None
  def observe(self,w):self.words.append(w);self.s=cf.augment(self.words,cf.reader.get(self.words));return {'filters':self.s['filters']}
  def finish(self):return cf.finish(self.ca,self.words,self.s,cfg['mode'])
 live,times=run(Live,reqs);expected=results['joint_final'];audits.append(dict(split=split,requests=len(reqs),matched=sum(all(a[k]==b[k] for k in ('final','searches','score','commits')) for a,b in zip(live,expected)),p95_ms=float(np.percentile(times,95)*1000)))
 print('parity',audits[-1],flush=True)
# Overlap check AFTER freezing (not used to revise examples). Prior requests only for audit, never runtime input.
prior=cf.read(cf.START/'dev.jsonl');train=cf.read(cf.WORK/'syn'/'train'/'annotated.jsonl');others=[]
for split in ('validation','calibration','test','stress'):others+=cf.read(cf.WORK/'syn'/split/'annotated.jsonl')
import re
norm=lambda t:' '.join(re.findall(r'\w+',t.casefold()))
quality=[]
for split,reqs in rows.items():
 for label,ref in [('public_dev',prior),('synthetic_train',train),('other_synthetic',others)]:
  texts={norm(r['text']) for r in ref};targets={r['target'] for r in ref};quality.append(dict(split=split,reference=label,exact_normalized_text_overlap=sum(norm(r['text']) in texts for r in reqs),target_overlap=sum(r['target'] in targets for r in reqs),requests=len(reqs)))
 for r in reqs:assert len(r['words'])==len(r['trace']);assert ' '.join(r['words'])==r['text'];assert r['trace'][-1]['observed_filters']==r['filters'];assert r['trace'][-1]['target_unique'];assert all(' '.join(r['words'][e['start']-1:e['end']])==e['surface'] for e in r['events'])
for name,data in [('policy_metrics',metrics),('family_metrics',groups),('slot_metrics',slotmetrics),('paired_metrics',pairmetrics),('errors',errors),('live_parity',audits),('overlap_audit',quality)]:pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
for name,reqs in rows.items():
 print('audit',name,'words mean',statistics.mean(len(r['words']) for r in reqs),'unique targets',len({r['target'] for r in reqs}),flush=True)
# Audit sample for external review: select 2 examples per family, independent of correctness.
review=[]
for name,reqs in rows.items():
 for family in sorted(set(r['family'] for r in reqs)):
  for r in [r for r in reqs if r['family']==family][:2]:review.append({'id':r['id'],'family':family,'text':r['text'],'expected_filters':json.dumps(r['filters']),'review_semantic_match':'','review_naturalness':'','notes':''})
pd.DataFrame(review).to_csv(OUT/'manual_review.csv',index=False)
print('COMPLETE',flush=True)
