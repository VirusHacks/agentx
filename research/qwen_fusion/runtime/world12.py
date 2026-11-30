"""AgentX 12A+B: causal final-intent edit distributions and counted policy replay.
No model sees request IDs, suffixes, target IDs, or catalogue rows as features.
The evaluator alone uses the targets and gold final constraints.
"""
import json, math, random, time, re, hashlib, gc
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib
from symbolic_reader import Reader, KEYS, norm
import symbolic_reader as sr
from state_tracker import replay, rule_removals, pending_rule
from evaluate import Tools, score_one, summarise, run as official_run
from search import load_catalogue, tokens
from difflib import SequenceMatcher

@lru_cache(maxsize=100000)
def ratio(a,b): return SequenceMatcher(None,a,b).ratio()
class CachedMatcher:
    def __init__(self,unused,a,b): self.a=a; self.b=b
    def ratio(self): return ratio(self.a,self.b)
sr.SequenceMatcher=CachedMatcher

COPY='__copy__'; NONE='__none__'; OTHER='__other__'
LENGTH_BINS=[0,1,3,6,10,16,24,40,80,160,100000]
# indices correspond to intervals; expected lengths use train-only empirical means.
PRICE_STEP=250

def read(p):
    with open(p,encoding='utf-8') as f: return [json.loads(x) for x in f if x.strip()]
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def jsonl(p,rows):
    with open(p,'w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def clean(f):return {k:(int(v) if k=='max_price' else str(v)) for k,v in (f or {}).items() if k in KEYS and v is not None and v!=''}
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def load_parts(data, cfg):
    d=Path(data); s=d/'synthetic';f=d/'fresh'; st=d/'starter'
    original=read(s/'train.jsonl');compact=read(s/'train_compact.jsonl')
    rng=random.Random(cfg['seed']);rng.shuffle(original)
    # Group parent and compact variant. Separate held-out request families for risk calibration.
    n=min(cfg['train_requests'],len(original));original=original[:n];ids={r['id'] for r in original}
    train=original+[r for r in compact if r.get('parent_id') in ids] if cfg['compact'] else original
    cal=read(s/'calibration.jsonl');rng.shuffle(cal);mid=len(cal)//2
    parts={'train':train,'validation':read(s/'validation.jsonl'),'risk_fit':cal[:mid],'policy_select':cal[mid:], 'test':read(s/'test.jsonl'),'stress':read(s/'stress.jsonl'),'fresh':read(f/'core.jsonl'),'paired':read(f/'paired.jsonl'),'public':read(st/'dev.jsonl')}
    if cfg['eval_limit']:
        parts={k:(v if k=='train' else v[:cfg['eval_limit']]) for k,v in parts.items()}
    groups={k:{r.get('parent_id',r['id']) for r in v} for k,v in parts.items()}
    for i,k in enumerate(groups):
        for j in list(groups)[i+1:]:assert not groups[k]&groups[j],(k,j)
    assert all(r['words'] and r['target'] for v in parts.values() for r in v)
    return parts

def make_schema(data,train):
    # Catalogue domains only, no product-specific index in runtime model.
    cat=load_catalogue(Path(data)/'starter/catalogue.csv')
    vocab={k:sorted({str(p[k]) for p in cat if p[k]}) for k in KEYS[:-1]}
    prices=[int(r['filters']['max_price']) for r in train if r['filters'].get('max_price') is not None]
    maxbin=max(prices,default=10000)//PRICE_STEP
    classes=[[COPY,NONE]+vocab[k]+[OTHER] for k in KEYS[:-1]]+[[COPY,NONE]+[str(i) for i in range(maxbin+1)]+[OTHER], [str(i) for i in range(len(LENGTH_BINS)-1)], ['0','1']]
    return {'vocab':vocab,'classes':classes,'price_step':PRICE_STEP,'length_bins':LENGTH_BINS}

class StateReader:
    def __init__(self,schema):self.base=Reader(schema['vocab'],7)
    def get(self,words,final=False):
        raw=self.base.parse(words,final=final);s=replay(words,raw['events'],rule_removals(words),negation=True)
        s['pending']=[] if final else raw['pending_slots'];s['revision']=False if final else pending_rule(words,s['events'],raw)
        s['filters']=clean(s['filters']);return s

def prefix_seed(words,seed):
    raw=json.dumps([seed,words],ensure_ascii=False,separators=(',',':')).encode('utf-8')
    return int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),'little')

def lb(n):return min(len(LENGTH_BINS)-2,int(np.searchsorted(LENGTH_BINS,n,side='right')-1))
def encode_target(r,t,s,schema):
    g=clean(r['filters']);f=s['filters'];cls=schema['classes'];out=[]
    for i,k in enumerate(KEYS):
        v=g.get(k); a=COPY if v==f.get(k) else NONE if v is None else str(v//PRICE_STEP if k=='max_price' else v)
        out.append(cls[i].index(a) if a in cls[i] else cls[i].index(OTHER))
    out+=[lb(len(r['words'])-t),int(any(e.get('operation') in ('REPLACE','REMOVE') and e['end']>t for e in r.get('events',[])))]
    return out

def record(r,t,state,schema,labels=True):
    words=r['words'][:t];o={'words':words,'state':state,'t':t}
    if labels:o['y']=encode_target(r,t,state,schema);o['remaining']=len(r['words'])-t
    return o

def features(o):
    s=o['state'];f=s['filters'];w=[norm(x) for x in o['words']];t=o['t'];d={}
    for k in KEYS:
        v=f.get(k);d['has:'+k]=1 if v is not None else 0
        if v is not None:d[k+'='+str(v//PRICE_STEP if k=='max_price' else v)]=1
        d['pending:'+k]=int(k in s['pending'])
    d.update({'tbin:'+str(min(t//4,15)):1,'pending':int(bool(s['pending'])),'rev':int(s['revision']),'since_event:'+str(min(t-max([e['end'] for e in s['events']],default=0),8)):1})
    for i,x in enumerate(w[-8:][::-1]):d['tail:'+str(i)+':'+x]=1
    for x in w:d['word:'+x]=1
    for i in range(len(w)-1):d['bigram:'+w[i]+' '+w[i+1]]=1
    return d

def markov_key(o,level):
    s=o['state'];f=s['filters'];mask=tuple(k in f for k in KEYS)
    if level==0:return (mask,min(o['t']//4,15),bool(s['pending']),bool(s['revision']),f.get('category'))
    if level==1:return (mask,min(o['t']//4,15),bool(s['revision']))
    if level==2:return (mask,)
    return ()

def prepare(parts,reader,schema,cfg):
    bank={}; request_rows={};gold_issues=[]
    for name,reqs in parts.items():
        rows=[];idx=[];start=time.perf_counter()
        for r in reqs:
            n=len(r['words']);states=[]
            # Every prefix for causal policy replay, subsample training labels by stride.
            tt=sorted(set(range(1,n+1,cfg['train_stride'] if name=='train' else 1))|{n})
            for t in tt:
                s=reader.get(r['words'][:t]);o=record(r,t,s,schema,labels=name!='public');states.append(len(rows));rows.append(o)
            idx.append(states)
            if name!='public':
                g={}
                for e in sorted(r['events'],key=lambda e:e['end']):
                    if e['operation']=='REMOVE':g.pop(e['slot'],None)
                    elif e['operation'] in ('SET','REPLACE'):g[e['slot']]=e['value']
                if clean(g)!=clean(r['filters']):gold_issues.append((name,r['id']))
        bank[name]=rows;request_rows[name]=idx
        print(name,len(reqs),'requests',len(rows),'prefixes',round(time.perf_counter()-start,2),'s',flush=True)
    assert not gold_issues, gold_issues[:10]
    return bank,request_rows

class Classical:
    def fit(self,rows):
        self.y=np.array([o['y'] for o in rows],dtype=np.int16);self.tables=[defaultdict(list) for _ in range(4)]
        self.hash=FeatureHasher(n_features=2**15,input_type='dict',alternate_sign=False)
        from sklearn.preprocessing import normalize
        self.X=normalize(self.hash.transform([features(o) for o in rows]).astype(np.float32))
        for i,o in enumerate(rows):
            for l,tab in enumerate(self.tables):tab[markov_key(o,l)].append(i)
        return self
    def sample(self,rows,n,method,seed):
        out=np.empty((len(rows),n,7),np.int16)
        if method=='knn':
            from sklearn.preprocessing import normalize
            X=normalize(self.hash.transform([features(o) for o in rows]).astype(np.float32))
            for start in range(0,len(rows),64):
                sim=(X[start:start+64]@self.X.T).toarray();k=min(32,self.X.shape[0]);ind=np.argpartition(sim,-k,axis=1)[:,-k:]
                for j,ix in enumerate(ind):
                    a=sim[j,ix];w=np.exp((a-a.max())/.12);rng=np.random.default_rng(prefix_seed(rows[start+j]['words'],seed));out[start+j]=self.y[rng.choice(ix,n,p=w/w.sum())]
        else:
            for j,o in enumerate(rows):
                rng=np.random.default_rng(prefix_seed(o['words'],seed))
                pool=next(self.tables[l][markov_key(o,l)] for l in range(4) if len(self.tables[l].get(markov_key(o,l),[]))>=min(12,len(self.y)))
                if method=='markov':out[j]=self.y[rng.choice(pool,n)]
                elif method=='independent':
                    for h in range(7):out[j,:,h]=self.y[rng.choice(pool,n),h]
                else:raise ValueError(method)
        return out

class Vocabulary:
    def __init__(self,rows,schema,max_words):
        counts=Counter(norm(w) for o in rows for w in o['words']);self.tokens=['<pad>','<unk>','<bos>']+[w for w,n in counts.most_common(6000) if n>=2 and w not in ('<pad>','<unk>','<bos>')];self.index={w:i for i,w in enumerate(self.tokens)};self.max_words=max_words;self.schema=schema
    def encode(self,rows):
        x=np.zeros((len(rows),self.max_words),np.int64);f=np.zeros((len(rows),12),np.float32);sizes=np.zeros(len(rows),np.int64)
        for i,o in enumerate(rows):
            words=[2]+[self.index.get(norm(w),1) for w in o['words'][-(self.max_words-1):]];sizes[i]=len(words);x[i,:len(words)]=words;s=o['state'];a=s['filters']
            for j,k in enumerate(KEYS):
                v=a.get(k);f[i,j]=int(v is not None);cls=self.schema['classes'][j];v=str(v//PRICE_STEP if k=='max_price' and v is not None else v);f[i,5+j]=(cls.index(v)/len(cls)) if v in cls else 0.
            f[i,10]=float(bool(s['pending']));f[i,11]=float(s['revision'])
        return tuple(torch.from_numpy(v) for v in (x,sizes,f))

class JointNet(nn.Module):
    """GRU or Transformer prefix encoder; autoregressive edit decoder over 7 fields."""
    def __init__(self,vocab_size,classes,max_words,kind='gru',dim=96):
        super().__init__();self.kind=kind;self.sizes=[len(c) for c in classes];self.emb=nn.Embedding(vocab_size,dim,padding_idx=0);self.pos=nn.Embedding(max_words,dim)
        if kind=='gru':self.encoder=nn.GRU(dim,dim,batch_first=True)
        else:self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,dropout=.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.context=nn.Sequential(nn.Linear(dim+12,dim),nn.Tanh());self.heads=nn.ModuleList(nn.Linear(dim,n) for n in self.sizes);self.out_emb=nn.ModuleList(nn.Embedding(n,dim) for n in self.sizes);self.decoder=nn.GRUCell(dim,dim)
    def encode(self,x,sizes,f):
        h=self.emb(x)
        if self.kind=='gru':h,_=self.encoder(h)
        else:h=self.encoder(h+self.pos(torch.arange(x.shape[1],device=x.device))[None],src_key_padding_mask=x.eq(0))
        return self.context(torch.cat((h[torch.arange(len(x),device=x.device),sizes-1],f),dim=-1))
    def forward(self,x,sizes,f,y):
        h=self.encode(x,sizes,f);logits=[]
        for j,head in enumerate(self.heads):
            logits.append(head(h));h=self.decoder(self.out_emb[j](y[:,j]),h)
        return logits
    @torch.no_grad()
    def sample(self,x,sizes,f,n,uniform):
        h=self.encode(x,sizes,f).repeat_interleave(n,dim=0);out=[]
        for j,head in enumerate(self.heads):
            cdf=head(h).float().softmax(-1).cumsum(-1);y=(cdf<uniform[:,:,j].reshape(-1,1)).sum(-1).clamp(max=self.sizes[j]-1);out.append(y);h=self.decoder(self.out_emb[j](y),h)
        return torch.stack(out,-1).reshape(len(x),n,7)

def train_net(kind,train,val,vocab,schema,cfg,out,device):
    seed_all(cfg['seed']);net=JointNet(len(vocab.tokens),schema['classes'],vocab.max_words,kind,cfg['dim']).to(device);opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr']);loss_fn=nn.CrossEntropyLoss();hist=[];best=math.inf
    def loader(rows,shuffle):return DataLoader(TensorDataset(*vocab.encode(rows),torch.tensor([o['y'] for o in rows])),batch_size=cfg['batch'],shuffle=shuffle,num_workers=0)
    tr,va=loader(train,True),loader(val,False)
    for ep in range(cfg['epochs']):
        begin=time.perf_counter();stats=[]
        for training,ld in [(True,tr),(False,va)]:
            net.train(training);tot=cnt=0
            with torch.set_grad_enabled(training):
                for x,s,f,y in ld:
                    x,s,f,y=[a.to(device) for a in (x,s,f,y)]
                    pred=net(x,s,f,y);loss=sum(loss_fn(p,y[:,j]) for j,p in enumerate(pred))/7
                    if training:opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
                    tot+=float(loss.detach())*len(x);cnt+=len(x)
            stats.append(tot/cnt)
        hist.append({'model':kind,'epoch':ep+1,'train_loss':stats[0],'val_loss':stats[1],'seconds':time.perf_counter()-begin});print(hist[-1],flush=True)
        if stats[1]<best:best=stats[1];torch.save(net.state_dict(),out/f'{kind}.pt')
    net.load_state_dict(torch.load(out/f'{kind}.pt',map_location=device,weights_only=True));net.eval();return net,hist

def sample_net(net,vocab,rows,n,device,seed):
    net.eval();res=[]
    uniforms=torch.from_numpy(np.stack([np.random.default_rng(prefix_seed(o['words'],seed)).random((n,7),dtype=np.float32) for o in rows]))
    loader=DataLoader(TensorDataset(*vocab.encode(rows),uniforms),batch_size=128,shuffle=False)
    for x,s,f,u in loader:res.append(net.sample(x.to(device),s.to(device),f.to(device),n,u.to(device)).cpu().numpy().astype(np.int16))
    return np.concatenate(res)

def decode(o,y,schema):
    f=dict(o['state']['filters']);unknown=False;price_interval=None
    for i,k in enumerate(KEYS):
        a=schema['classes'][i][int(y[i])]
        if a==COPY:continue
        if a==NONE:f.pop(k,None)
        elif a==OTHER:unknown=True;f.pop(k,None)
        elif k=='max_price':
            lo=int(a)*PRICE_STEP;price_interval=(lo,lo+PRICE_STEP-1);f[k]=lo
        else:f[k]=a
    return f,unknown,price_interval

def matches(p,f):return all(int(p['price'])<=v if k=='max_price' else str(p.get(k,'')).lower()==str(v).lower() for k,v in f.items())
def covers(old,new):return all(k in new and (new[k]<=v if k=='max_price' else new[k]==v) for k,v in old.items())
def filtered(hits,o):
    f=o['state']['filters'];ex=o['state']['exclusions'];q=set(tokens(' '.join(o['words'])))
    return sorted([p for p in hits if matches(p,f) and not any(str(p.get(k)) in vs for k,vs in ex.items())],key=lambda p:(-len(q&set(tokens(' '.join(str(p[k]) for k in ('title','brand','category','colour','size','description'))))),p['price']))

def make_probes(parts,bank,indices,cfg,reader):
    """One speculative search at a deterministic trigger. Prefix search/caching simulation.
    Each request additionally gets one counted final verification; no uncounted product lookup.
    """
    probes={};base={}
    for name,reqs in parts.items():
        if name=='train':continue
        entries=[];finals=[]
        for r,ii in zip(reqs,indices[name]):
            tools=Tools();hit=None;search_f=None;search_t=None;candidate_history=[];prev=None;stable=0
            for i in ii:
                o=bank[name][i];f=o['state']['filters'];t=o['t'];pending=bool(o['state']['pending'] or o['state']['revision']);ready='category' in f and 'colour' in f and len(f)>=cfg['min_slots'] and not pending
                if hit is None and ready:
                    hit=tools.search(' '.join(o['words']),f,k=cfg['search_k']);search_f=dict(f);search_t=t
                if hit is None:continue
                # A truncated cache cannot certify uniqueness even if its filtered subset is a singleton.
                valid=filtered(hit,o) if covers(search_f,f) and len(hit)<cfg['search_k'] else []
                cid=valid[0]['product_id'] if len(valid)==1 and not pending else None
                stable=(stable+1 if cid and cid==prev else 1 if cid else 0);prev=cid
                if cid:
                    entries.append({'row':i,'id':r['id'],'t':t,'candidate':valid[0],'hits':hit,'search_f':search_f,'search_t':search_t,'stable':stable,'correct':int(cid==r['target']),'remaining':len(r['words'])-t})
            s=reader.get(r['words'],final=True);f=s['filters'];h=tools.search(' '.join(r['words']),f,k=cfg['search_k']);h=[p for p in h if not any(str(p.get(k)) in vs for k,vs in s['exclusions'].items())]
            final=h[0]['product_id'] if h else None
            finals.append({'id':r['id'],'final':final,'filters':f,'early_searched':search_t is not None,'search_t':search_t,'searches':tools.searches})
        probes[name]=entries;base[name]=finals
    return probes,base

def summarize_samples(samples,rows,schema,length_means,labels=True):
    if not labels:return None
    ys=np.array([o['y'] for o in rows]);eq=samples==ys[:,None,:];marg=eq.mean(axis=1);modes=np.stack([np.stack([np.bincount(s[:,j],minlength=len(schema['classes'][j])).argmax() for s in samples]) for j in range(7)],axis=1)
    # finite-sample log score with a stated Laplace floor; not exact neural NLL.
    joint=eq[:,:,:5].all(-1);p=(joint.sum(1)+.5)/(samples.shape[1]+1);out={'prefixes':len(rows),'joint_sample_hit':float(joint.any(1).mean()),'joint_sample_log_score':float(-np.log(p).mean()),'joint_mode_accuracy':float((modes[:,:5]==ys[:,:5]).all(1).mean()),'remaining_mae':float(np.mean(np.abs(np.array(length_means)[samples[:,:,5]].mean(1)-np.array([o['remaining'] for o in rows]))))}
    for j,k in enumerate(KEYS):out[k+'_mode_acc']=float((modes[:,j]==ys[:,j]).mean());out[k+'_brier_multiclass']=float(np.mean([np.sum((np.bincount(s[:,j],minlength=len(schema['classes'][j]))/len(s)-np.eye(len(schema['classes'][j]))[y[j]])**2) for s,y in zip(samples,ys)]))
    rev=samples[:,:,6].mean(1);out['future_revision_brier']=float(np.mean((rev-ys[:,6])**2));out['future_revision_auroc']=float(roc_auc_score(ys[:,6],rev)) if len(set(ys[:,6]))>1 else None
    return out

def survival(o,samples,e,schema,length_means):
    # A future state only certifies a unique product if the original search covers it.
    # Budget interval uncertainty is evaluated at both bounds, not rounded into certainty.
    p=e['candidate'];lo=hi=cert=covered=0
    for y in samples:
        f,unknown,interval=decode(o,y,schema);upper=dict(f)
        if interval:upper['max_price']=interval[1]
        if not unknown:
            lo+=matches(p,f);hi+=matches(p,upper)
            if covers(e['search_f'],upper):
                covered+=1
                if matches(p,f) and sum(matches(x,upper) for x in e['hits'])==1:cert+=1
        else:hi+=1 # unresolved scenario is possible, not certain
    n=len(samples);rem=np.array(length_means)[samples[:,5]]
    return [lo/n,hi/n,cert/n,covered/n,float(samples[:,6].mean()),float(rem.mean()),float((rem/(o['t']+rem)).mean()),float(o['t']),float(len(o['state']['filters'])),float(e['stable']),float(len(e['hits'])),float(bool(o['state']['revision'])),float(p['price'])/10000]

def risk_fit(X,y,entries):
    if len(set(y))<2:return None,float(np.mean(y)) if len(y) else 0.
    counts=Counter(e['id'] for e in entries);weights=np.array([1/counts[e['id']] for e in entries]);weights*=len(weights)/weights.sum()
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,C=.5,random_state=42)).fit(X,y,logisticregression__sample_weight=weights),float(np.average(y,weights=weights))
def risk_predict(model,prior,X):return model.predict_proba(X)[:,1] if model is not None and len(X) else np.full(len(X),prior)

def policy_rows(reqs,finals,entries,p,threshold,mode,min_gain=0.):
    by=defaultdict(list)
    for e,pr in zip(entries,p):by[e['id']].append((e,float(pr)))
    out=[]
    for r,b in zip(reqs,finals):
        commit=[]
        if mode not in ('wait','prefetch_only'):
            for e,pr in by[r['id']]:
                if e['stable']<1:continue
                # Predicted expected early gain, including worst-case additional search cost.
                gain=.6*pr*e['pred_early']-(1-pr)-.02
                if mode=='singleton' or (pr>=threshold and gain>=min_gain):commit=[(e['t'],e['candidate']['product_id'])];break
        searches=1 if mode=='wait' else b['searches'];out.append(score_one(r,commit,b['final'] or (commit[-1][1] if commit else None),searches,b['filters']))
    return out

def live_parity(reader,cl,nets,vocab,method,risk,prior,chosen,schema,length_means,cfg,device,reqs,expected):
    class Agent:
        def __init__(self,tools):self.tools=tools
        def start(self,request_id):self.words=[];self.hits=None;self.search_f=None;self.prev=None;self.stable=0;self.committed=False
        def observe(self,word):
            self.words.append(word);t=len(self.words);s=reader.get(self.words);f=s['filters'];pending=bool(s['pending'] or s['revision']);o={'words':list(self.words),'state':s,'t':t}
            mode=chosen['mode'];ready='category' in f and 'colour' in f and len(f)>=cfg['min_slots'] and not pending
            if mode=='wait' or self.committed:return None
            if self.hits is None and ready:self.hits=self.tools.search(' '.join(self.words),f,k=cfg['search_k']);self.search_f=dict(f)
            if self.hits is None:return None
            valid=filtered(self.hits,o) if covers(self.search_f,f) and len(self.hits)<cfg['search_k'] else []
            cid=valid[0]['product_id'] if len(valid)==1 and not pending else None
            self.stable=self.stable+1 if cid and cid==self.prev else 1 if cid else 0;self.prev=cid
            if not cid:return None
            allow=mode=='singleton'
            if mode=='risk':
                e={'candidate':valid[0],'hits':self.hits,'search_f':self.search_f,'stable':self.stable}
                sm=cl.sample([o],cfg['samples'],method,cfg['seed'])[0] if method in ('independent','markov','knn') else sample_net(nets[method],vocab,[o],cfg['samples'],device,cfg['seed'])[0]
                x=survival(o,sm,e,schema,length_means);pr=float(risk_predict(risk,prior,np.array([x]))[0]);gain=.6*pr*x[6]-(1-pr)-.02
                allow=pr>=chosen['threshold'] and gain>=chosen['gain']
            if allow:self.committed=True;return {'commit':cid}
        def finish(self):
            s=reader.get(self.words,final=True);h=self.tools.search(' '.join(self.words),s['filters'],k=cfg['search_k']);h=[p for p in h if not any(str(p.get(k)) in vs for k,vs in s['exclusions'].items())];return h[0]['product_id'] if h else None
    # Original synthetic text is joined from the same words. Verify before exact comparison.
    rows,times=official_run(Agent,reqs);fields=['final','commits','searches','wrong_commits','score'];assert len(rows)==len(expected)
    equal=[all(a[k]==b[k] for k in fields) for a,b in zip(rows,expected)]
    report={'model':method,'requests':len(rows),'matched':sum(equal),'p95_observe_ms':float(np.percentile(times,95)*1000),'mismatches':[r['id'] for r,ok in zip(rows,equal) if not ok]}
    assert all(equal),report
    return report

def run(data,out,cfg):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True);seed_all(cfg['seed']);torch.set_num_threads(cfg.get('cpu_threads',4));device=torch.device('cuda' if torch.cuda.is_available() and not cfg.get('force_cpu') else 'cpu');print('device',device,'config',cfg,flush=True)
    parts=load_parts(data,cfg);schema=make_schema(data,parts['train']);reader=StateReader(schema);dump(out/'schema.json',schema);dump(out/'config.json',cfg)
    bank,indices=prepare(parts,reader,schema,cfg);train=bank['train'];val=bank['validation'];length_means=[]
    for i in range(len(LENGTH_BINS)-1):
        z=[o['remaining'] for o in train if o['y'][5]==i];length_means.append(float(np.mean(z)) if z else float(LENGTH_BINS[i]))
    dump(out/'length_means.json',length_means)
    print('fit classical',flush=True);cl=Classical().fit(train);joblib.dump(cl,out/'classical.joblib',compress=3)
    vocab=Vocabulary(train,schema,cfg['max_words']);dump(out/'vocabulary.json',{'tokens':vocab.tokens,'max_words':vocab.max_words})
    nets={};history=[]
    for kind in cfg['neural_models']:
        nets[kind],h=train_net(kind,train,val,vocab,schema,cfg,out,device);history+=h
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    probes,base=make_probes(parts,bank,indices,cfg,reader)
    methods=['independent','markov','knn']+list(nets);metrics=[];pairchecks=[];livechecks=[];riskmetrics=[];polmetrics=[];all_predictions={};all_scores={};selection=[]
    for method in methods:
        print('evaluate',method,flush=True);risk_features={};probs={};truth={}
        for name in parts:
            if name=='train':continue
            # Evaluate representative prefix positions plus every actual candidate opportunity.
            eval_indices=sorted({i for ii in indices[name] for i in (ii[0],ii[len(ii)//4],ii[len(ii)//2],ii[(3*len(ii))//4],ii[-1])}|{e['row'] for e in probes[name]})
            rows=[bank[name][i] for i in eval_indices];lookup={i:j for j,i in enumerate(eval_indices)}
            unique=[];seen={};inv=[]
            for o in rows:
                key=tuple(o['words'])
                if key not in seen:seen[key]=len(unique);unique.append(o)
                inv.append(seen[key])
            us=cl.sample(unique,cfg['samples'],method,cfg['seed']) if method in ('independent','markov','knn') else sample_net(nets[method],vocab,unique,cfg['samples'],device,cfg['seed'])
            samples=us[np.array(inv)]
            met=summarize_samples(samples,rows,schema,length_means,labels=name!='public')
            if met:metrics.append({'model':method,'split':name,**met})
            X=[];y=[]
            for e in probes[name]:
                o=bank[name][e['row']];x=survival(o,samples[lookup[e['row']]],e,schema,length_means);X.append(x);y.append(e['correct'])
            risk_features[name]=np.array(X,dtype=float).reshape(-1,13);truth[name]=np.array(y,dtype=int)
        risk,prior=risk_fit(risk_features['risk_fit'],truth['risk_fit'],probes['risk_fit']);joblib.dump({'model':risk,'prior':prior},out/f'risk_{method}.joblib')
        for name,X in risk_features.items():
            p=risk_predict(risk,prior,X);probs[name]=p;y=truth[name]
            if len(y):
                for label,pr in [('raw_compatibility',X[:,0]),('unique_covered',X[:,2]),('calibrated_risk',p)]:riskmetrics.append({'model':method,'split':name,'estimator':label,'n':len(y),'positives':int(y.sum()),'brier':float(brier_score_loss(y,pr)),'auroc':float(roc_auc_score(y,pr)) if len(set(y))>1 else None})
            for e,x in zip(probes[name],X):e['pred_early']=float(x[6])
            all_predictions[(method,name)]=[{'id':e['id'],'t':e['t'],'candidate':e['candidate']['product_id'],'probability':float(pr),'correct':e['correct'],'pred_early':e['pred_early'],'compatibility':float(x[0]),'covered_unique':float(x[2])} for e,pr,x in zip(probes[name],p,X)]
        # Identical observed prefixes must not reveal which paired branch will occur.
        by_pair=defaultdict(list)
        for r in parts['paired']:by_pair[r['pair_id']].append(r)
        pred_by_id=defaultdict(dict)
        for p in all_predictions[(method,'paired')]:pred_by_id[p['id']][p['t']]=p
        for pid,rr in by_pair.items():
            if len(rr)!=2:continue
            a,b=rr;shared=min(a['shared_prefix_words'],b['shared_prefix_words']);aa=pred_by_id[a['id']];bb=pred_by_id[b['id']]
            for t in sorted((set(aa)&set(bb))):
                if t>shared:continue
                pa,pb=aa[t],bb[t];same=pa['candidate']==pb['candidate'] and abs(pa['probability']-pb['probability'])<1e-6
                pairchecks.append({'model':method,'pair_id':pid,'t':t,'candidate_equal':pa['candidate']==pb['candidate'],'probability_a':pa['probability'],'probability_b':pb['probability'],'consistent':same})
                assert same,(method,pid,t)
        # Select on reserved policy_select ONLY. Safe WAIT is an explicit alternative.
        sweep=[];name='policy_select'
        for mode,thr,gain in [('wait',1.,0.),('singleton',0.,0.)]+[('risk',t,g) for t in (.85,.90,.95,.97,.99,.995) for g in (0.,.03)]:
            rr=policy_rows(parts[name],base[name],probes[name],probs[name],thr,mode,gain);s=summarise(rr);sweep.append({'model':method,'mode':mode,'threshold':thr,'gain':gain,**s})
        # Do not select singleton if any wrong commit; prefer wait on tied scores.
        safe=[x for x in sweep if x['wrong_commits']==0];chosen=max(safe,key=lambda x:(x['score'],x['mode']=='wait',-x['searches']));selection.extend(sweep)
        all_scores[method]=chosen
        for name in risk_features:
            # restore per-method predicted earliness (shared probe objects).
            for e,x in zip(probes[name],risk_features[name]):e['pred_early']=float(x[6])
            for mode,thr,gain,label in [('wait',1.,0.,'wait'),('prefetch_only',1.,0.,'prefetch_only'),('singleton',0.,0.,'singleton'),(chosen['mode'],chosen['threshold'],chosen['gain'],'selected')]:
                rr=policy_rows(parts[name],base[name],probes[name],probs[name],thr,mode,gain);polmetrics.append({'model':method,'split':name,'policy':label,'mode':mode,'threshold':thr,'gain':gain,**summarise(rr)})
                if label=='selected':jsonl(out/f'{method}_{name}_selected.jsonl',rr)
        if cfg.get('live_n',10):
            n=min(cfg.get('live_n',10),len(parts['validation']))
            # Restore validation-specific early gains before policy replay.
            for e,x in zip(probes['validation'],risk_features['validation']):e['pred_early']=float(x[6])
            expected=policy_rows(parts['validation'],base['validation'],probes['validation'],probs['validation'],chosen['threshold'],chosen['mode'],chosen['gain'])[:n]
            livechecks.append(live_parity(reader,cl,nets,vocab,method,risk,prior,chosen,schema,length_means,cfg,device,parts['validation'][:n],expected))
        print('selected',method,chosen['mode'],round(chosen['score'],3),flush=True)
    for (m,s),p in all_predictions.items():jsonl(out/f'{m}_{s}_candidate_predictions.jsonl',p)
    for name,rows in [('world_metrics',metrics),('candidate_metrics',riskmetrics),('policy_metrics',polmetrics),('policy_sweep',selection),('paired_consistency',pairchecks)]:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    dump(out/'live_parity.json',livechecks);dump(out/'selection.json',all_scores);dump(out/'dataset_counts.json',{k:{'requests':len(parts[k]),'prefixes':len(bank[k]),'candidate_opportunities':len(probes.get(k,[]))} for k in parts});return pd.DataFrame(polmetrics)
