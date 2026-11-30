"""AgentX final runtime: prefix-only, no catalogue lookups outside counted tools.
Offline replay injects predictions by observed word sequence, never by request ID.
"""
import json, time, math, re, os
from pathlib import Path
import numpy as np
import joblib
from planner13 import Engine, intersect, clean as pclean
from neural import clean, matches, new_reader, KEYS
import slm11 as slm
from search import tokens

HERE=Path(__file__).resolve().parent

def clean_state(f,schema): return clean(pclean(f),schema)
def common(fs): return {k:v for k,v in fs[0].items() if all(f.get(k)==v for f in fs[1:])}
def majority(a,b,c):
    out={}
    for k in KEYS:
        x,y,z=a.get(k),b.get(k),c.get(k)
        v=x if x==y or x==z else y if y==z else z
        if v is not None:out[k]=v
    return out

def features(w,a,b,st):
    text=' '.join(w).lower()
    return [len(w),len(a),len(b),sum(a.get(k)!=b.get(k) for k in KEYS),int(st['pending']),st['revisions'],
            int(bool(re.search(r'\d+\.\d+|\b(?:half|double|extra|hundred|thousand|hazaar|hazar|lakh|grand)\b',text))),
            int(bool(re.search(r'\b(?:actually|instead|not|rather|sorry|forget|wait|meant|except)\b',text))),
            int(bool(re.search(r'\b(?:wala|wali|chahiye|rang|ka|ki|mein|nahi|haan|tak|se|wala)\b',text))),
            *[int(k in a) for k in KEYS],*[int(k in b) for k in KEYS],*[int(a.get(k)!=b.get(k)) for k in KEYS]]

def route_decision(config,models,w,st):
    route=config['route']
    if route!='adaptive':return route
    a,b,z=st;f=features(w,a,b,z);rule=config.get('rule')
    if rule=='disagreement':use=f[3]>0 or f[4]>0
    elif rule=='complexity':use=f[3]>0 or any(f[i] for i in (4,5,6,7,8))
    elif rule=='strict_easy':use=f[3]>0 or any(f[i] for i in (4,5,6,7,8)) or len(a)<4
    else:use=float(models['router'].predict_proba([f])[0,1])>=config['gate']
    return config['q_route'] if use else config['cheap_route']

class Retrieval:
    def __init__(self,tools,k=64):self.tools=tools;self.k=k;self.cache=None;self.calls=0
    def lookup(self,w,f):
        q=' '.join(w)
        if self.cache is not None:
            old,rows,oldq=self.cache
            # Only complete supersets can answer new queries. Re-rank using official stable tie order.
            # When query changes and scores/price tie, catalogue order is not available; do not reuse ambiguous ties.
            if len(rows)<self.k and all(k in f and (f[k]<=v if k=='max_price' else f[k]==v) for k,v in old.items()):
                sub=[p for p in rows if matches(p,f)]
                if len(sub)<=1:return sub,True
                if q==oldq:return sub,True
        rows=self.tools.search(q,f,k=self.k);self.calls+=1;self.cache=(dict(f),rows,q)
        return rows,len(rows)<self.k

class Core:
    def __init__(self,root):
        self.root=Path(root);self.schema=json.loads((self.root/'schema.json').read_text());self.engine=Engine(self.root,samples=32);self.reader=new_reader(self.schema)
    def state(self,w):
        st=self.engine.get(w);a=clean_state(self.reader.parse(w,final=True)['filters'],self.schema);b=clean_state(st['b'],self.schema)
        return a,b,st
    def final(self,ret,w,p,route,st=None):
        a,b,st=st or self.state(w);valid=bool(p and p['valid']);c=clean_state(p['filters'],self.schema) if valid else a
        # For invalid JSON follow symbolic fallback, matching the original SLM experiment.
        if route.startswith('q_') and not valid:route='symbolic'
        if route=='symbolic':fs=[a]
        elif route=='classical':fs=[b,a]
        elif route=='classical_union':fs=[a,b]
        elif route=='q_neural':fs=[c,a]
        elif route=='q_union_s':fs=[a,c]
        elif route=='q_union_q':fs=[c,a]
        elif route=='q_union_3s':fs=[a,c,b]
        elif route=='q_union_3q':fs=[c,a,b]
        elif route=='q_majority':fs=[clean_state(majority(a,b,c),self.schema),c,a,b]
        elif route=='q_semantic':fs=[clean_state({**a,**{k:c[k] for k in ('size','max_price') if k in c}},self.schema),c,a,b]
        else:raise ValueError(route)
        fs=list({tuple(sorted(f.items())):f for f in fs}.values())
        # Exact baseline routes (direct preferred, only fallback on no hit).
        if route in ('symbolic','classical','q_neural'):
            for f in fs:
                rows,_=ret.lookup(w,f)
                if rows:return rows[0]['product_id'],f
            return None,fs[0]
        h,complete=ret.lookup(w,common(fs))
        if complete:
            groups=[[x for x in h if matches(x,f)] for f in fs]
            for i,g in enumerate(groups):
                if len(g)==1:return g[0]['product_id'],fs[i]
            for i,g in enumerate(groups):
                if g:return g[0]['product_id'],fs[i]
            return None,fs[0]
        for f in fs:
            h,_=ret.lookup(w,f)
            if h:return h[0]['product_id'],f
        return None,fs[0]
    def early_features(self,w,st):
        a,b,s=st
        if not self.engine.eligible(s) or len(w)<6:return None
        x,ys=self.engine.pre(s)
        return x,ys

class LiveQwen:
    def __init__(self,root):
        self.root=Path(root);self.cfg=json.loads((self.root/'qwen_config.json').read_text());self.schema=json.loads((self.root/'schema.json').read_text());self.model=None;self.calls=0
    def __call__(self,w):
        if self.model is None:
            if not (self.root/'adapter'/'adapter_model.safetensors').is_file():raise FileNotFoundError('Download/copy the private adapter into adapter/; see README.')
            self.model,self.tok,_=slm.load_model(self.cfg,train=False,adapter=str(self.root/'adapter'))
        self.calls+=1
        return slm.generate(self.model,self.tok,self.schema,[list(w)],{**self.cfg,'gen_batch':1})[0]

class HybridAgent:
    def __init__(self,tools,root,config,core=None,predict=None,models=None):
        self.tools=tools;self.root=Path(root);self.core=core or Core(root);self.cfg=config
        self.models=models if models is not None else joblib.load(self.root/'controllers.joblib');self.predict=predict or LiveQwen(root);self.qwen_calls=0
    def start(self,request_id):
        self.words=[];self.ret=Retrieval(self.tools);self.probed=False;self.commit=None;self.trace=[]
    def observe(self,word):
        self.words.append(word);c=self.cfg.get('early',{});w=self.words
        if c.get('mode','wait')=='wait' or self.probed:return None
        # Trigger from a cheap symbolic parse, not from unseen final length.
        if not slm.eligible(w,self.core.reader,self.core.schema,{'min_probe_words':6}):return None
        self.probed=True;st=self.core.state(w);info=self.core.early_features(w,st)
        if info is None:return None
        pre,ys=info;pre_p=float(self.models['pre'].predict_proba([pre])[0,1]) if self.models.get('pre') is not None else 0.
        if c['mode']=='risk' and pre_p<c['pre']:return None
        f=intersect(st[2]['a'],st[2]['b']);hits,complete=self.ret.lookup(w,f)
        p=self.core.engine.candidate(st[2],(f,hits)) if complete else None
        if p is None:return None
        post=self.core.engine.post(st[2],pre,ys,(f,hits),p)
        prob=float(self.models['post'].predict_proba([post])[0,1]) if self.models.get('post') is not None else 0.
        if self.models.get('cal') is not None:prob=float(self.models['cal'].predict_proba([[prob]])[0,1])
        if c['mode']=='risk' and prob<c['post']:return None
        # Require high confidence and expected benefit above cost, based only on observed prefix.
        if c['mode']=='risk' and .6*prob*float(pre[18])-(1-prob)-.02<=0:return None
        self.commit=p['product_id'];return {'commit':self.commit,'filters':f,'confidence':prob}
    def finish(self):
        st=self.core.state(self.words);route=self.cfg['route'];p=None
        route=route_decision(self.cfg,self.models,self.words,st)
        if route.startswith('q_'):
            p=self.predict(self.words);self.qwen_calls+=1
        cid,f=self.core.final(self.ret,self.words,p,route,st)
        self.trace.append({'route':route,'filters':f,'final':cid});return cid

class Agent(HybridAgent):
    def __init__(self,tools):
        root=HERE;super().__init__(tools,root,json.loads((root/'selection.json').read_text()))
