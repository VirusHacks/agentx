"""Prefix-only features. The caller supplies actual counted search results; no gold data."""
import math,re
from collections import Counter,defaultdict
from functools import lru_cache
from difflib import SequenceMatcher
import numpy as np
import symbolic_reader as sr
from state_tracker import merged_events,replay,rule_removals,pending_rule
KEYS=sr.KEYS
@lru_cache(maxsize=100000)
def ratio(a,b):return SequenceMatcher(None,a,b).ratio()
class CachedMatcher:
 def __init__(self,unused,a,b):self.a=a;self.b=b
 def ratio(self):return ratio(self.a,self.b)
sr.SequenceMatcher=CachedMatcher

def tok(x):return re.findall(r'[a-z0-9]+',x.lower())
class CategoryBM25:
 def __init__(self,categories,train):
  self.categories=sorted(categories);forms=defaultdict(set)
  for r in train:
   for e in r['events']:
    if e['slot']=='category' and e['value'] and e['form']!='typo':forms[e['value']].add(e['surface'])
  docs=[Counter(tok(' '.join([c]+sorted(forms[c])))) for c in self.categories];df=Counter(t for d in docs for t in d);avg=np.mean([sum(d.values()) for d in docs]);self.weights=[{t:math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5))*n*2.5/(n+1.5*(.25+.75*sum(d.values())/avg)) for t,n in d.items()} for d in docs]
 def predict(self,text):
  q=set(tok(text));scores=sorted([(sum(d.get(t,0) for t in q),c) for c,d in zip(self.categories,self.weights)],key=lambda p:(-p[0],p[1]));a,b=scores[:2];return (a[1] if a[0]>0 else None,a[0],a[0]-b[0])

def perception(words,symbolic,spans,bm,lr,lr_conf):
 state=replay(words,merged_events(symbolic,spans),rule_removals(words),negation=True)
 # Freeze BM25 as the category resolver, except an explicit category removal/exclusion.
 cat_ops=[e for e in state['events'] if e['slot']=='category']
 if not cat_ops or cat_ops[-1]['operation']!='REMOVE':
  if bm[0] not in state['exclusions'].get('category',[]):state['filters']['category']=bm[0]
 state.update(pending_slots=symbolic['pending_slots'],revision_pending=pending_rule(words,state['events'],symbolic),bm25_score=bm[1],bm25_margin=bm[2],lr_category=lr,lr_conf=float(lr_conf),symbolic_category=symbolic['filters']['category'])
 return state

def candidate_features(state,hits,previous):
 # hits are returned by tools.search, not by private catalogue lookup.
 valid=[p for p in hits if all(str(p.get(k)) not in vals for k,vals in state['exclusions'].items())]
 top=valid[0] if valid else None;cid=top['product_id'] if top else None
 same=cid is not None and cid==previous.get('candidate')
 return dict(candidate=cid,stable_words=(previous.get('stable_words',0)+1 if same else int(cid is not None)),n_candidates=len(valid),truncated=int(len(hits)>=64),score_margin=(top['score']-valid[1]['score'] if len(valid)>1 else 0),candidate_price=(top['price'] if top else 0),changed=int(cid!=previous.get('candidate')))

def features(words,state,candidate,previous):
 f=state['filters'];t=len(words);w=[sr.norm(x) for x in words];tail=w[-5:];d={'t':t,'resolved':sum(v is not None for v in f.values()),'revision_pending':int(state['revision_pending']),'n_pending':len(state['pending_slots']),'events_seen':len(state['events']),'revisions_seen':sum(e['operation']=='REPLACE' for e in state['events']),'removals_seen':sum(e['operation']=='REMOVE' for e in state['events']),'exclusions_seen':sum(map(len,state['exclusions'].values())),'bm25_score':state['bm25_score'],'bm25_margin':state['bm25_margin'],'lr_conf':state['lr_conf'],'lr_agree':int(f['category'] is not None and f['category']==state['lr_category']),'sym_agree':int(f['category'] is not None and f['category']==state['symbolic_category']),'filter_changes':sum(f[k]!=previous.get('filters',{}).get(k) for k in KEYS),'since_event':t-max([e['end'] for e in state['events']],default=0),'n_candidates':candidate['n_candidates'],'truncated':candidate['truncated'],'candidate_present':int(candidate['candidate'] is not None),'stable_words':candidate['stable_words'],'candidate_changed':candidate['changed'],'score_margin':candidate['score_margin'],'candidate_price':candidate['candidate_price'],'budget':f['max_price'] or 0,'last_punct':int(words[-1].endswith(('.',',','!','?'))),'tail_polite':int(any(x in {'please','thanks','thank','kindly'} for x in tail))}
 for k in KEYS:d['has_'+k]=int(f[k] is not None);d['pending_'+k]=int(k in state['pending_slots'])
 # No product IDs, request IDs, family, bucket, final length or gold labels in features.
 d['category='+str(f['category'])]=1
 for i,x in enumerate(reversed(tail)):
  d[f'tail{i}='+x]=1
  if i<4:d[f'pair{i}='+tail[-i-2]+' '+x if len(tail)>i+1 else f'pair{i}=BOS']=1
 return d
