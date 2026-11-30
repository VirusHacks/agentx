"""Notebook 07. Causal, counted-search controller. No evaluation files loaded by Agent."""
from pathlib import Path
from functools import lru_cache
import math,time,joblib,numpy as np
from search import tokens, FILTER_FIELDS
from symbolic_reader import Reader,KEYS
from forecast_features import perception,candidate_features,features,CategoryBM25
from forecast_models import pred,apply_cal

class Perception:
 def __init__(self,assets):
  p=Path(assets); self.base=Reader(joblib.load(p/'vocab.joblib'),7)
  self.entity=joblib.load(p/'entity_model.joblib');self.char=joblib.load(p/'char_lr.joblib');self.bm=joblib.load(p/'bm25.joblib')
  # Compatibility with older sklearn: the 1.8 checkpoint omits multi_class.
  classifier=self.char.steps[-1][1]
  if not hasattr(classifier,'multi_class'):
   classifier.multi_class='auto'
 def batch(self,seqs):
  texts=[' '.join(w) for w in seqs];spans=self.entity.predict_batch(seqs,'context_bio');cp=self.char.predict_proba(texts);ci=cp.argmax(axis=1);out=[]
  for i,(w,(_,entities)) in enumerate(zip(seqs,spans)):
   lr=self.char.classes_[ci[i]];out.append(perception(w,self.base.parse(w),entities,self.bm.predict(texts[i]),None if lr=='__unknown__' else lr,cp[i,ci[i]]))
  return out
 def get(self,words):return self.batch([list(words)])[0]

class Forecast:
 def __init__(self,assets):
  p=Path(assets);self.bundle=joblib.load(p/'forecast_models.joblib');self.length=joblib.load(p/'length_models.joblib');self.search_bundle=joblib.load(p/'search_models.joblib') if (p/'search_models.joblib').exists() else None
 def search_value(self,d,name):return self._search_value(tuple(sorted(d.items())),name)
 @lru_cache(maxsize=100000)
 def _search_value(self,key,name):
  b=self.search_bundle;return float(b['models'][name].predict(b['vectorizer'].transform([dict(key)]))[0])
 def get(self,d,extra=False):return self._get(tuple(sorted(d.items())),extra)
 @lru_cache(maxsize=100000)
 def _get(self,key,extra):
  X=self.bundle['vectorizer'].transform([dict(key)]);b=self.bundle;out={}
  for task in (['candidate_correct','future_revision','end_now'] if extra else ['candidate_correct']):
   s=b['selected'][task];name=s['model'];p=np.array([s['prior']]) if name=='prior' else pred(b['models'][task][name],X);out[task]=float(apply_cal(b['calibrators'][(task,name)],p)[0])
  if extra:
   l=self.length;out['remaining']=max(0,float(l['models'][l['selected']].predict(X)[0])) if l['selected'] in l['models'] else l['mean']
  return out

def presearch_features(words,state,previous):
 d=features(words,state,candidate_features(state,[],{}),previous)
 for k in ['n_candidates','truncated','candidate_present','stable_words','candidate_changed','score_margin','candidate_price']:d.pop(k,None)
 return d

def active(f):return {k:v for k,v in f.items() if v is not None}
def covers(old,new):
 for k,v in old.items():
  if k=='max_price':
   if k not in new or new[k]>v:return False
  elif new.get(k)!=v:return False
 return True

def matches(p,f):
 return all(p['price']<=v if k=='max_price' else str(p.get(k,'')).lower()==str(v).lower() for k,v in f.items())
def excluded(p,state):return any(str(p.get(k)) in vals for k,vals in state['exclusions'].items())
def rerank(hits,query,f):
 q=set(tokens(query));out=[]
 for p in hits:
  if matches(p,f):
   score=len(q & set(tokens(' '.join(str(p[k]) for k in ('title','brand','category','colour','size','description')))))
   out.append(dict(p,score=score))
 return sorted(out,key=lambda p:(-p['score'],p['price']))

class Cache:
 def __init__(self,tools,k=64):self.tools=tools;self.k=k;self.hits=[];self.filters=None;self.query=None;self.count=0
 def lookup(self,f,query):
  if self.filters is None:return None
  if f==self.filters and query==self.query:return self.hits
  if len(self.hits)>=self.k or not covers(self.filters,f):return None
  return rerank(self.hits,query,f)
 def search(self,f,query):
  self.hits=self.tools.search(query,f,k=self.k);self.filters=dict(f);self.query=query;self.count+=1;return self.hits

DEFAULT={'name':'safe_final','schedule':'never','gate':'never','min_slots':3,'threshold':.97,'stable':1,'max_early_searches':2,'risk_floor':.97,'wait_margin':.0}
class Controller:
 def __init__(self,tools,reader,forecast,config=None):self.tools=tools;self.reader=reader;self.forecast=forecast;self.cfg={**DEFAULT,**(config or {})}
 def start(self,request_id):
  self.words=[];self.previous={};self.state=None;self.cache=Cache(self.tools);self.committed=None;self.trace=[];self.last_probe_filters=None
 def observe(self,word):
  self.words.append(word);query=' '.join(self.words);state=self.reader.get(self.words);self.state=state;f=active(state['filters']);c=self.cfg;pending=bool(state['pending_slots'] or state['revision_pending']);hits=self.cache.lookup(f,query);searched=False
  # Search only with sufficient observed evidence, no pending expression, and a bounded early budget.
  ready=len(f)>=c['min_slots'] and ('category' in f or ('brand' in f and 'colour' in f and 'size' in f))
  if c['schedule']=='evidence':ready=ready and (('size' in f or 'max_price' in f) or len(f)>=4)
  if c['schedule']=='late':ready=ready and len(f)>=4
  if c['schedule'].startswith('learned_') and ready and hits is None and not pending and not self.committed and self.cache.count<c['max_early_searches']:
   ready=self.forecast.search_value(presearch_features(self.words,state,self.previous),c['schedule'][8:])>=c.get('search_value_min',.02)
  if c['schedule']!='never' and not self.committed and not pending and ready and hits is None and self.cache.count<c['max_early_searches'] and f!=self.last_probe_filters:
   hits=self.cache.search(f,query);self.last_probe_filters=dict(f);searched=True
  cand=candidate_features(state,hits or [],self.previous);d=features(self.words,state,cand,self.previous);self.previous={**cand,'filters':dict(state['filters'])};p=None;action='SEARCH' if searched else 'WAIT';commit=None
  eligible=hits is not None and cand['n_candidates']==1 and not cand['truncated'] and not pending and cand['stable_words']>=c['stable'] and self.committed is None
  if eligible and c['gate']!='never':
   if c['gate']=='singleton':allow=True
   else:
    extra=c['gate']=='dynamic';forecast=self.forecast.get(d,extra);p=forecast['candidate_correct'];allow=p>=c['threshold']
    if extra:
     remaining=forecast['remaining'];e=remaining/(len(self.words)+remaining) if remaining else 0.;gain=.6*p*e-(1-p)
     # Myopic reward comparison with waiting to finish; conservative floor and correction margin.
     allow=p>=c['risk_floor'] and gain>c['wait_margin']+.02*forecast['future_revision']
   if allow:self.committed=cand['candidate'];commit=self.committed;action='SEARCH+COMMIT' if searched else 'COMMIT'
  self.trace.append(dict(t=len(self.words),action=action,searches=self.cache.count,candidate=cand['candidate'],count=cand['n_candidates'],truncated=cand['truncated'],pending=pending,confidence=p,filters=dict(state['filters'])))
  return {'filters':dict(state['filters']),**({'confidence':p} if p is not None else {}),**({'commit':commit} if commit else {})}
 def finish(self):
  query=' '.join(self.words);state=self.state or self.reader.get(self.words);f=active(state['filters']);hits=self.cache.lookup(f,query)
  # A complete cache is enough for a unique candidate; otherwise repeat the official ranking if needed.
  valid=[p for p in (hits or []) if not excluded(p,state)]
  if hits is None or len(hits)>=self.cache.k or len(valid)!=1:
   hits=self.cache.search(f,query);valid=[p for p in hits if not excluded(p,state)]
  return valid[0]['product_id'] if valid else None

class Agent(Controller):
 def __init__(self,tools):
  import json
  root=Path(__file__).resolve().parent;assets=root/'assets';config=json.loads((root/'selected_policy.json').read_text())
  super().__init__(tools,Perception(assets),Forecast(assets),config)
