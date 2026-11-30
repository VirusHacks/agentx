import re,random
from collections import Counter,defaultdict
from functools import lru_cache
from difflib import SequenceMatcher
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier
from symbolic_reader import ALIASES,amount_at,norm,NUMBER_WORDS
SLOTS=('colour','size','brand','max_price')
def clean(s):return ' '.join(norm(w) for w in s.split())
class SpanReader:
 def __init__(self,vocab,train):
  self.lex={k:{} for k in SLOTS[:-1]}
  for k in self.lex:
   for v in vocab[k]:
    for s in [v]+ALIASES.get(k,{}).get(v,[]):self.lex[k][clean(s)]=v
  counts=defaultdict(Counter)
  for r in train:
   for e in r['events']:
    if e['slot'] in self.lex and e['value'] is not None:counts[e['slot'],clean(e['surface'])][e['value']]+=1
  for (k,s),c in counts.items():
   if len(c)==1:self.lex[k][s]=next(iter(c))
  self.tokenlex=defaultdict(set)
  for k,forms in self.lex.items():
   for s in forms:
    for w in s.split():self.tokenlex[w].add(k)
 @lru_cache(maxsize=80000)
 def features(self,window,context):
  w=window[2];n=norm(w);d={'w='+n:1,'upper':int(w.isupper()),'digits':int(n.isdigit()),'hasdigit':int(any(c.isdigit() for c in n)),'numberword':int(n in NUMBER_WORDS),'len':min(len(n),15)}
  for k in self.tokenlex.get(n,[]):d['lex='+k]=1
  for j in (1,2,3):
   if len(n)>=j:d['pre='+n[:j]]=1;d['suf='+n[-j:]]=1
  if context:
   for j in (0,1,3,4):
    q=norm(window[j]);d[f'ctx{j}='+q]=1
    if q in NUMBER_WORDS or q.isdigit():d[f'num{j}']=1
    for k in self.tokenlex.get(q,[]):d[f'ctxlex{j}='+k]=1
   d['leftpair='+norm(window[1])+'|'+n]=1;d['rightpair='+n+'|'+norm(window[3])]=1
  return d
 def seq_features(self,words,context):
  w=['<BOS>']*2+list(words)+['<EOS>']*2
  return [self.features(tuple(w[i:i+5]) if context else ('','',w[i+2],'',''),context) for i in range(len(words))]
 def tags(self,r,t):
  y=['O']*t
  for e in r['events']:
   k=e['slot']
   if k not in SLOTS or e['end']>t:continue
   if e['operation']=='REMOVE':k='remove_'+k
   for j in range(e['value_start']-1,e['value_end']):y[j]=('B-' if j==e['value_start']-1 else 'I-')+k
  return y
 def sequences(self,train):
  rng=random.Random(42);out=[]
  for r in train:
   n=len(r['words']);cuts={n,rng.randint(1,n),rng.randint(1,n)}
   if r['events']:
    e=rng.choice(r['events']);cuts|={max(1,e['end']-1),e['end']}
   for t in sorted(cuts):out.append((r['words'][:t],self.tags(r,t)))
  return out
 def fit(self,train):
  seqs=self.sequences(train);self.models={}
  for name,ctx in [('lexical_bio',False),('context_bio',True)]:
   X=[f for w,y in seqs for f in self.seq_features(w,ctx)];Y=[t for w,y in seqs for t in y];vec=DictVectorizer();xx=vec.fit_transform(X);clf=SGDClassifier(loss='log_loss',alpha=3e-5,max_iter=30,tol=1e-4,random_state=42,average=True).fit(xx,Y);self.models[name]=(vec,clf,ctx);print(name,len(Y),'tokens',len(vec.feature_names_),'features',flush=True)
  return self
 @lru_cache(maxsize=20000)
 def normalize(self,k,s):
  if k=='max_price':
   w=s.split();x=amount_at([norm(v) for v in w],w,0,True) if w else None
   return x[0] if x and x[1]==len(w) else None
  s=clean(s);lex=self.lex[k]
  if s in lex:return lex[s]
  w=s.split();hits=[(j-i,lex[' '.join(w[i:j])]) for i in range(len(w)) for j in range(i+1,len(w)+1) if ' '.join(w[i:j]) in lex]
  if hits:
   m=max(x[0] for x in hits);v={v for l,v in hits if l==m};return next(iter(v)) if len(v)==1 else None
  if k=='size' or len(s)<4:return None
  scores={}
  for p,v in lex.items():
   if abs(len(p)-len(s))<=2:scores[v]=max(scores.get(v,0),SequenceMatcher(None,p,s).ratio())
  rank=sorted(scores.items(),key=lambda x:-x[1]);return rank[0][0] if rank and rank[0][1]>=.84 and (len(rank)==1 or rank[0][1]-rank[1][1]>=.08) else None
 def decode(self,w,tags,conf=None):
  state=dict.fromkeys(SLOTS);spans=[];i=0
  while i<len(tags):
   if tags[i]=='O':i+=1;continue
   k=tags[i][2:];j=i+1
   while j<len(tags) and tags[j]=='I-'+k:j+=1
   s=' '.join(w[i:j]);v=None if k.startswith('remove_') else self.normalize(k,s)
   if k.startswith('remove_'):state[k[7:]]=None
   elif v is not None:state[k]=v
   spans.append(dict(slot=k,start=i+1,end=j,surface=s,value=v,confidence=float(min(conf[i:j])) if conf is not None else None));i=j
  return state,spans
 def predict_batch(self,seqs,name):
  vec,clf,ctx=self.models[name];out=[]
  for lo in range(0,len(seqs),256):
   batch=seqs[lo:lo+256];X=[f for w in batch for f in self.seq_features(w,ctx)];p=clf.predict_proba(vec.transform(X));ix=p.argmax(axis=1);tags=clf.classes_[ix];conf=p[np.arange(len(ix)),ix];a=0
   for w in batch:
    b=a+len(w);out.append(self.decode(w,tags[a:b],conf[a:b]));a=b
  return out
 def predict(self,words,name='context_bio'):return self.predict_batch([list(words)],name)[0]
