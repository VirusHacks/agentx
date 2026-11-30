"""Two-stage, causal, counted-search planner. Train/eval helpers are not called by Agent."""
import json, time, random, shutil, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from evaluate import Tools, score_one, summarise, run as official_run
from search import tokens
from policy_engine import Perception
from world12 import StateReader, record, decode, covers, matches, markov_key, prefix_seed
from symbolic_reader import KEYS, norm

HERE=Path(__file__).resolve().parent

def read(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,default=lambda a:a.item() if isinstance(a,np.generic) else str(a)))
def clean(f): return {k:(int(v) if k=='max_price' else str(v)) for k,v in f.items() if k in KEYS and v is not None and v!=''}
def intersect(a,b): return {k:v for k,v in a.items() if b.get(k)==v}
def exclude(h,ex): return [p for p in h if not any(str(p.get(k)) in vs for k,vs in ex.items())]
def rank(h,w):
    q=set(tokens(' '.join(w)))
    return sorted(h,key=lambda p:(-len(q&set(tokens(' '.join(str(p[k]) for k in ('title','brand','category','colour','size','description'))))),p['price']))

class Engine:
    def __init__(self,root=HERE,samples=32,seed=42,k=64):
        root=Path(root); self.cl=Perception(root/'assets');self.schema=json.loads((root/'world_assets/schema.json').read_text());self.world=StateReader(self.schema)
        self.markov=joblib.load(root/'world_assets/classical.joblib');self.length=np.asarray(json.loads((root/'world_assets/length_means.json').read_text()));self.samples=samples;self.seed=seed;self.k=k
    def states(self,seqs):
        cs=self.cl.batch(seqs);out=[]
        for w,c in zip(seqs,cs):
            s=self.world.get(w);a=clean(s['filters']);b=clean(c['filters']);ex=c.get('exclusions',{});removed={}
            for e in c.get('events',[]):
                if e['operation']=='REMOVE':removed[e['slot']]=True
                elif e['operation'] in ('SET','REPLACE'):removed[e['slot']]=False
            for f in (a,b):
                for k in list(f):
                    if removed.get(k) or f[k] in ex.get(k,[]):f.pop(k)
            pending=bool(s['pending'] or s['revision'] or c.get('pending_slots') or c.get('revision_pending'))
            out.append(dict(words=list(w),a=a,b=b,ex=ex,pending=pending,world=record({'words':w},len(w),s,self.schema,labels=False),event_end=max([e['end'] for e in c['events']],default=0),revisions=sum(e['operation']=='REPLACE' for e in c['events'])))
        return out
    def get(self,w):return self.states([w])[0]
    def eligible(self,s):
        f=intersect(s['a'],s['b']);return not s['pending'] and 'category' in f and 'colour' in f and len(f)>=2
    def samples_for(self,s):
        o=s['world'];return self.markov.sample([o],self.samples,'markov',self.seed)[0]
    def pre(self,s):
        a,b=s['a'],s['b'];w=s['words'];t=len(w);ys=self.samples_for(s);rem=self.length[ys[:,5]];f=intersect(a,b)
        # All features are available without a search. No catalogue products or gold data.
        stay=np.mean(np.all(ys[:,:5]==0,axis=1)) # COPY is class zero
        return np.asarray([t,len(a),len(b),len(f),sum(a.get(k)!=b.get(k) for k in KEYS),s['revisions'],t-s['event_end'],int(w[-1].endswith(('.',',','!','?'))),int(norm(w[-1]) in ('please','thanks','kindly','you','much')),int(s['pending']),*map(lambda k:int(k in f),KEYS),float(stay),float(ys[:,6].mean()),float(rem.mean()),float(np.mean(rem/(t+rem))),float(np.mean(ys[:,5]==0))],dtype=np.float32),ys
    def retrieve(self,tools,s):
        f=intersect(s['a'],s['b']);h=tools.search(' '.join(s['words']),f,k=self.k);return f,h
    def candidate(self,s,cache):
        f,h=cache
        if s['pending'] or len(h)>=self.k or not all(covers(f,x) for x in (s['a'],s['b'])):return None
        h=exclude(h,s['ex']);aa=[p for p in h if matches(p,s['a'])];bb=[p for p in h if matches(p,s['b'])]
        if len(aa)==len(bb)==1 and aa[0]['product_id']==bb[0]['product_id']:return aa[0]
        return None
    def post(self,s,pre,ys,cache,p):
        f,h=cache;lo=hi=cert=covered=0
        for y in ys:
            g,unknown,interval=decode(s['world'],y,self.schema);up=dict(g)
            if interval:up['max_price']=interval[1]
            if unknown:hi+=1;continue
            lo+=matches(p,g);hi+=matches(p,up)
            if covers(f,up):
                covered+=1
                if matches(p,g) and sum(matches(x,up) for x in h)==1:cert+=1
        n=len(ys)
        return np.concatenate((pre,np.asarray([len(h),p['price']/10000,lo/n,hi/n,cert/n,covered/n],np.float32)))
    def final(self,tools,s,route):
        a,b=s['a'],s['b'];primary,alt=(a,b) if route.startswith('symbolic') else (b,a);q=' '.join(s['words']);ex=s['ex']
        if route.endswith('union') and primary!=alt:
            f=intersect(primary,alt);h=tools.search(q,f,k=self.k)
            if len(h)<self.k:
                h=exclude(h,ex);lists=[[p for p in h if matches(p,g)] for g in (primary,alt)]
                for z in lists:
                    if len(z)==1:return z[0]['product_id']
                for z in lists:
                    if z:return z[0]['product_id']
                return None
        h=exclude(tools.search(q,primary,k=self.k),ex)
        if h:return h[0]['product_id']
        if route.endswith('union') and alt!=primary:
            h=exclude(tools.search(q,alt,k=self.k),ex)
            if h:return h[0]['product_id']
        return None

def fit_classifier(X,y):
    if len(y)==0 or len(set(y))<2:return float(np.mean(y)) if len(y) else 0.
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=3.,min_samples_leaf=20,random_state=42).fit(X,y)
def probs(m,X):return np.full(len(X),m) if isinstance(m,float) else m.predict_proba(X)[:,1]
def fit_reg(X,y):
    return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=3.,min_samples_leaf=20,random_state=42).fit(X,y) if len(y)>10 else float(np.mean(y)) if len(y) else -.02
def reg(m,X):return np.full(len(X),m) if isinstance(m,float) else m.predict(X)
def logit(p):return np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1-1e-5)).reshape(-1,1)
def calibrated(m,cal,X):
    p=probs(m,X);return cal.predict_proba(logit(p))[:,1] if cal is not None and len(p) else p

def baseline(req,ss,engine,route):
    tools=Tools();final=engine.final(tools,ss[-1],route);return score_one(req,[],final,tools.searches,ss[-1]['a'])

def replay_states(engine,reqs):
    # Bounded batches per request keep memory usage predictable. Same parser in live agent.
    return [engine.states([r['words'][:t] for t in range(1,len(r['words'])+1)]) for r in reqs]

def branches(reqs,states,engine,route):
    out=[];bases=[]
    for r,ss in zip(reqs,states):
        base=baseline(r,ss,engine,route);bases.append(base);rows=[]
        for s in ss:
            if not engine.eligible(s):continue
            pre,ys=engine.pre(s);cache=engine.retrieve(Tools(),s);p=engine.candidate(s,cache);t=len(s['words']);post=engine.post(s,pre,ys,cache,p) if p else None
            commit=score_one(r,[(t,p['product_id'])] if p else [],base['final'] or (p['product_id'] if p else None),base['searches']+1,s['a'])
            rows.append(dict(t=t,pre=pre,post=post,correct=int(p is not None and p['product_id']==r['target']),gain=commit['score']-base['score'],cache=cache,cid=p['product_id'] if p else None))
        out.append(rows)
    return out,bases

def flatten(branches):return [b for rr in branches for b in rr]
def pre_score(bundle,pre):return float(reg(bundle['search'],np.asarray([pre]))[0])
def risk_score(bundle,post):return float(calibrated(bundle['risk'],bundle['cal'],np.asarray([post]))[0])

def select_actions(req,ss,engine,bundle,policy,tools,base=None,trace=None):
    # Offline simulation uses the same runtime state machine as Agent.observe. No future input.
    ctrl=Controller(engine,bundle,policy,tools);commits=[]
    for s in ss:
        a=ctrl.step(s)
        if a.get('commit'):commits.append((len(s['words']),a['commit']))
    final=engine.final(tools,ss[-1],bundle['route']);z=score_one(req,commits,final or (commits[-1][1] if commits else None),tools.searches,ss[-1]['a']);z.update(search_at=ctrl.search_at,committed=bool(commits));return z

class Controller:
    def __init__(self,engine,bundle,policy,tools):
        self.engine=engine;self.bundle=bundle;self.policy=policy;self.tools=tools;self.cache=None;self.search_at=None;self.committed=False
    def step(self,s):
        e=self.engine;p=self.policy;out={'filters':s['a']}
        if p['mode']=='wait' or self.committed or not e.eligible(s):return out
        if self.cache is None:
            pre,ys=e.pre(s)
            if p['mode'] not in ('singleton','always') and pre_score(self.bundle,pre)<p['search']:return out
            self.cache=e.retrieve(self.tools,s);self.search_at=len(s['words'])
        if p['mode']=='always':return out
        candidate=e.candidate(s,self.cache)
        if candidate is None:return out
        pre,ys=e.pre(s);post=e.post(s,pre,ys,self.cache,candidate);risk=risk_score(self.bundle,post);out['confidence']=risk
        # Approximate incremental utility: reward for right early commit, cost for wrong commit.
        expected=risk*.6*pre[18]-(1-risk)
        if p['mode']=='singleton' or (risk>=p['risk'] and expected>=p['utility']):
            out['commit']=candidate['product_id'];self.committed=True
        return out

def evaluate_policy(reqs,states,e,bundle,p):return [select_actions(r,s,e,bundle,p,Tools()) for r,s in zip(reqs,states)]

class Agent:
    def __init__(self,tools,root=HERE,bundle=None,policy=None):
        self.tools=tools;root=Path(root);self.bundle=bundle or joblib.load(root/'planner.joblib');self.policy=policy or self.bundle['policy'];cfg=self.bundle['cfg'];self.e=Engine(root,cfg['samples'],cfg['seed'],cfg['search_k'])
    def start(self,request_id):self.words=[];self.c=Controller(self.e,self.bundle,self.policy,self.tools);self.last=None
    def observe(self,word):self.words.append(word);self.last=self.e.get(self.words);return self.c.step(self.last)
    def finish(self):return self.e.final(self.tools,self.last,self.bundle['route']) if self.last else None

def execute(data,out,cfg):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=random.Random(cfg['seed']);e=Engine(data/'src',cfg['samples'],cfg['seed'],cfg['search_k']);syn=data/'synthetic';fresh=data/'fresh'
    train=read(syn/'train.jsonl');rng.shuffle(train);n=min(len(train),cfg['train_requests']);train=train[:n];mid=n//2
    cal=read(syn/'calibration.jsonl');rng.shuffle(cal);cm=len(cal)//2
    parts={'risk_train':train[:mid],'search_train':train[mid:],'risk_cal':cal[:cm],'policy_select':cal[cm:],'validation':read(syn/'validation.jsonl'),'test':read(syn/'test.jsonl'),'stress':read(syn/'stress.jsonl'),'fresh':read(fresh/'core.jsonl'),'paired':read(fresh/'paired.jsonl'),'public':read(data/'starter/dev.jsonl')}
    if cfg.get('eval_limit'):parts={k:(v if k.endswith('_train') else v[:cfg['eval_limit']]) for k,v in parts.items()}
    groups=[{r['id'] for r in v} for v in parts.values()];assert sum(map(len,groups))==len(set.union(*groups))
    states={}
    for k,reqs in parts.items():
        t=time.perf_counter();states[k]=replay_states(e,reqs);print(k,len(reqs),'requests',round(time.perf_counter()-t,2),'s',flush=True)
    routes=['symbolic_union','classical_union','symbolic','classical'];rmetrics=[]
    for route in routes:rmetrics.append({'route':route,**summarise([baseline(r,s,e,route) for r,s in zip(parts['validation'],states['validation'])])})
    route=max(rmetrics,key=lambda x:(x['score'],-x['searches']))['route'];pd.DataFrame(rmetrics).to_csv(out/'final_routes.csv',index=False);print('Final route',route,flush=True)
    bran={};bases={}
    for k in ('risk_train','search_train','risk_cal'):
        bran[k],bases[k]=branches(parts[k],states[k],e,route);print('Counterfactual branches',k,len(flatten(bran[k])),flush=True)
    risk_rows=[b for b in flatten(bran['risk_train']) if b['post'] is not None];X=np.array([b['post'] for b in risk_rows]);y=np.array([b['correct'] for b in risk_rows]);assert len(y)>0,'No eligible candidate examples';risk=fit_classifier(X,y)
    crows=[b for b in flatten(bran['risk_cal']) if b['post'] is not None];cy=np.asarray([b['correct'] for b in crows]);cp=probs(risk,np.array([b['post'] for b in crows])) if crows else np.array([]);calibrator=LogisticRegression(C=1.).fit(logit(cp),cy) if len(set(cy))==2 else None
    if calibrator is not None:cp=calibrator.predict_proba(logit(cp))[:,1]
    # Learn the value of a search if the fixed reference gate would commit immediately;
    # use independent requests from risk fitting. Waiting with no commit costs one extra search.
    sr=flatten(bran['search_train']);assert sr
    gate=float(cfg['train_gate']);X2=np.array([b['pre'] for b in sr]);targets=np.full(len(sr),-.02)
    inds=[i for i,b in enumerate(sr) if b['post'] is not None]
    if inds:
        pp=calibrated(risk,calibrator,np.array([sr[i]['post'] for i in inds]));
        for i,p in zip(inds,pp):
            if p>=gate:targets[i]=sr[i]['gain']
    search=fit_reg(X2,targets);bundle={'cfg':cfg,'route':route,'risk':risk,'cal':calibrator,'search':search}
    audit={'risk_examples':len(y),'risk_positive':int(y.sum()),'risk_negative':int(len(y)-y.sum()),'cal_examples':len(cy),'cal_brier':float(brier_score_loss(cy,cp)) if len(cy) else None,'cal_auroc':float(roc_auc_score(cy,cp)) if len(set(cy))==2 else None,'search_examples':len(sr),'search_positive_utility':int((targets>0).sum()),'train_gate':gate};dump(out/'training_audit.json',audit);print(audit,flush=True)
    wait={'mode':'wait','search':1.,'risk':1.,'utility':1.};policies={'wait':wait,'prefetch_only':{'mode':'always','search':-1.,'risk':1.,'utility':1.},'singleton':{'mode':'singleton','search':-1.,'risk':0.,'utility':-1.}}
    for s in (-.02,-.005,0.,.01,.025):
        for p in (.9,.95,.98,.99):policies[f'gate_{s}_{p}']={'mode':'learned','search':s,'risk':p,'utility':0.}
    # Cache search results in offline sweep via a fresh counted Tools instance per request. No cross-request cache.
    # Only policy_select determines thresholds; validation, public, fresh etc remain diagnostic.
    sweep=[]
    for name,p in policies.items():
        z=evaluate_policy(parts['policy_select'],states['policy_select'],e,bundle,p);sweep.append({'policy':name,**p,**summarise(z)})
    eligible=[r for r in sweep if r['wrong_commits']==0];best=max(eligible,key=lambda x:(x['score'],-x['searches'],x['policy']=='wait'))['policy'];bundle['policy']=policies[best];pd.DataFrame(sweep).to_csv(out/'policy_sweep.csv',index=False);dump(out/'selection.json',{'policy':best,'config':policies[best],'route':route,'basis':'policy_select score; zero observed wrong commits; fewer searches on ties'});joblib.dump(bundle,out/'planner.joblib',compress=3);print('Selected',best,flush=True)
    metrics=[];selected={}
    # Compare selected with fixed baselines and strongest learned policy on selection, even if unsafe.
    learned=max([r for r in sweep if r['mode']=='learned'],key=lambda x:x['score'])['policy']
    names=list(dict.fromkeys(['wait','prefetch_only','singleton',learned,best]));
    for k in ('policy_select','validation','test','stress','fresh','paired','public'):
        for name in names:
            z=evaluate_policy(parts[k],states[k],e,bundle,policies[name]);metrics.append({'split':k,'policy':name,**summarise(z)})
            if name==best:selected[k]=z
        print(k,'selected',summarise(selected[k]),flush=True)
    df=pd.DataFrame(metrics);df.to_csv(out/'policy_metrics.csv',index=False)
    for k,z in selected.items():
        with (out/f'{k}_selected.jsonl').open('w') as f:
            for x in z:f.write(json.dumps(x)+'\n')
    # Test deterministic identical observed prefixes on the paired benchmark (including controller action).
    seen={};nchecks=0;conflicts=[]
    for r,ss in zip(parts['paired'],states['paired']):
        tools=Tools();c=Controller(e,bundle,bundle['policy'],tools)
        for s in ss:
            a=c.step(s);key=tuple(s['words']);val=(a,tools.searches)
            if key in seen:nchecks+=1;conflicts.extend([list(key)] if seen[key]!=val else [])
            seen[key]=val
    dump(out/'identical_prefix.json',{'checks':nchecks,'mismatches':conflicts});assert not conflicts
    # Exercise both selected and non-wait policy to ensure active paths match official evaluator.
    parity=[]
    for name in list(dict.fromkeys([best,'singleton',learned])):
        class Live(Agent):
            def __init__(self,tools):super().__init__(tools,data/'src',bundle,policies[name])
        req=parts['validation'][:cfg['live_n']];expected=evaluate_policy(req,states['validation'][:len(req)],e,bundle,policies[name]);actual,times=official_run(Live,req);fields=('id','final','score','commits','searches','wrong_commits');bad=[a['id'] for a,b in zip(actual,expected) if any(a[k]!=b[k] for k in fields)];assert len(actual)==len(expected)
        parity.append({'policy':name,'matched':len(actual)-len(bad),'total':len(actual),'mismatches':bad,'observe_p95_ms':float(np.percentile(times,95)*1000) if times else None});assert not bad,parity[-1]
    dump(out/'live_parity.json',parity)
    pkg=out/'planner_agent';pkg.mkdir(exist_ok=True)
    for fn in ('planner13.py','world12.py','symbolic_reader.py','state_tracker.py','policy_engine.py','forecast_features.py','forecast_models.py','entity_reader.py'):shutil.copy2(data/'src'/fn,pkg/fn)
    for d in ('assets','world_assets'):shutil.copytree(data/'src'/d,pkg/d,dirs_exist_ok=True)
    shutil.copy2(out/'planner.joblib',pkg/'planner.joblib');(pkg/'agent.py').write_text('from planner13 import Agent\n');(pkg/'requirements.txt').write_text('numpy\npandas\nscikit-learn\njoblib\ntorch\nxgboost\n')
    # Agent import expects official search/evaluate modules provided by starter kit. No benchmark files copied.
    shutil.make_archive(str(out/'agentx13_agent'),'zip',root_dir=pkg)
    reports=out/'reports';reports.mkdir(exist_ok=True)
    for f in out.iterdir():
        if f.is_file() and f.suffix in ('.json','.jsonl','.csv'):shutil.copy2(f,reports/f.name)
    shutil.make_archive(str(out/'agentx13_reports'),'zip',root_dir=reports)
    return df
