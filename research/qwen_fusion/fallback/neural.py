"""AgentX Notebook 10: causal multitask encoder and counted retrieval.
No model feature contains target IDs, future words, full request length or catalogue rows.
Only training labels and offline scoring use future information.
"""
import re, math, json, random, csv
from pathlib import Path
from decimal import Decimal, InvalidOperation
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from symbolic_reader import Reader, HINDI, ONES, TENS
SLOTS=('category','colour','size','brand')
KEYS=SLOTS+('max_price',)
FLAGS=tuple('future_'+s for s in KEYS)+('future_revision','completion')+tuple('pending_'+s for s in KEYS)+('revision_pending',)

def read(path):
    with open(path,encoding='utf-8') as f: return [json.loads(x) for x in f if x.strip()]

def active(d): return {k:v for k,v in d.items() if v is not None and v!=''}

def schema_from_catalogue(path):
    with open(path,encoding='utf-8') as f: rows=list(csv.DictReader(f))
    return {'classes':{k:[None]+sorted({r[k] for r in rows if r[k]}) for k in SLOTS},
            'size_by_category':{c:sorted({r['size'] for r in rows if r['category']==c and r['size']}) for c in sorted({r['category'] for r in rows})}}

def canonical(v,k):
    return None if v is None or v=='' else (int(v) if k=='max_price' else str(v))

def amount(text):
    """Exact, deliberately conservative normalizer for a *selected* amount span."""
    s=text.lower().replace('₹',' ').replace(',','').replace('-',' ').strip()
    s=re.sub(r'\b(?:rs\.?|inr|rupees?|bucks)\b',' ',s).strip(' .,:;!?')
    s=' '.join(s.split()); h=HINDI.get(s)
    if h is not None:return h
    m=re.fullmatch(r'(\d+(?:\.\d+)?)\s*(k|thousand|grand|hundred|lakh|hazaar|hazar|sau)?',s)
    if m:
        scale={None:1,'k':1000,'thousand':1000,'grand':1000,'hundred':100,'lakh':100000,'hazaar':1000,'hazar':1000,'sau':100}[m[2]]
        try: n=Decimal(m[1])*scale
        except InvalidOperation:return None
        return int(n) if 0<n<=10000000 and n==int(n) else None
    ws=s.split(); group=total=0
    if not ws:return None
    for w in ws:
        if w in ONES:group+=ONES[w]
        elif w in TENS:group+=TENS[w]
        elif w=='hundred':group=max(1,group)*100
        elif w in ('thousand','grand','lakh'):total+=max(1,group)*(100000 if w=='lakh' else 1000);group=0
        elif w=='and':continue
        else:return None
    return total+group if total+group>0 else None

def labels_for(r,t):
    # All event indices are one-based inclusive. Never expose event labels to model inputs.
    events=r['events']; done=[e for e in events if e['end']<=t]
    d=dict.fromkeys(KEYS); budget_span=None
    for e in done:
        k=e['slot']; op=e['operation']; d[k]=None if op=='REMOVE' else canonical(e['value'],k)
        if k=='max_price':budget_span=None if op=='REMOVE' else (e.get('value_start',e['start'])-1,e.get('value_end',e['end'])-1)
    future=[e for e in events if e['end']>t]
    pending={e['slot'] for e in future if e['start']<=t}
    revision=any(e['operation'] in ('REPLACE','REMOVE') and e['start']<=t for e in future)
    flags=[int(any(e['slot']==k for e in future)) for k in KEYS]+[int(any(e['operation'] in ('REPLACE','REMOVE') for e in future)),int(t==len(r['words']))]+[int(k in pending) for k in KEYS]+[int(revision)]
    return d,budget_span,flags,len(r['words'])-t

def make_examples(reqs,schema):
    vocab=schema['classes']; result=[]
    for r in reqs:
        n=len(r['words']); assert n>0
        for t in range(1,n+1):
            d,span,flags,remaining=labels_for(r,t)
            try:
                cur=[vocab[k].index(d[k]) for k in SLOTS]
                final=[vocab[k].index(canonical(r['filters'].get(k),k)) for k in SLOTS]
            except ValueError as e:raise ValueError(f'Invalid vocabulary in {r["id"]}') from e
            result.append({'id':r['id'],'t':t,'words':r['words'][:t],'cur':cur,'final':final,'span':span,'budget':int(d['max_price'] is not None),'flags':flags,'remaining':remaining,'weight':1.0/n})
        assert active(d)==active({k:canonical(r['filters'].get(k),k) for k in KEYS}),r['id']
    return result

class PrefixDataset(Dataset):
    def __init__(self,examples):self.examples=examples
    def __len__(self):return len(self.examples)
    def __getitem__(self,i):return self.examples[i]

class Collator:
    def __init__(self,tokenizer,max_len=128,labels=True):self.tok=tokenizer;self.max_len=max_len;self.labels=labels
    def __call__(self,rows):
        enc=self.tok([r['words'] for r in rows],is_split_into_words=True,padding=True,truncation=True,max_length=self.max_len,return_tensors='pt',return_token_type_ids=False)
        maps=[enc.word_ids(i) for i in range(len(rows))]
        first=torch.zeros_like(enc['input_ids'],dtype=torch.bool);last=first.clone(); first[:,0]=True;last[:,0]=True
        st=[];en=[]
        for i,(r,ids) in enumerate(zip(rows,maps)):
            a={};b={}
            for j,w in enumerate(ids):
                if w is not None:a.setdefault(w,j);b[w]=j
            for j in a.values():first[i,j]=True
            for j in b.values():last[i,j]=True
            if self.labels:
                span=r['span'];st.append(a.get(span[0],-100) if span else 0);en.append(b.get(span[1],-100) if span else 0)
        batch={k:enc[k] for k in ('input_ids','attention_mask')};batch.update(first=first,last=last)
        if self.labels:
            for k in ('cur','final','budget','remaining','flags','weight'):batch[k]=torch.tensor([r[k] for r in rows],dtype=torch.float32 if k in ('flags','remaining','weight') else torch.long)
            batch['start']=torch.tensor(st);batch['end']=torch.tensor(en)
        return batch, maps

class MultiTask(nn.Module):
    def __init__(self,encoder,schema):
        super().__init__();self.encoder=encoder;h=encoder.config.hidden_size
        self.pool=nn.Sequential(nn.LayerNorm(h),nn.Dropout(.1),nn.Linear(h,h),nn.GELU(),nn.Dropout(.1))
        self.current=nn.ModuleDict({k:nn.Linear(h,len(schema['classes'][k])) for k in SLOTS})
        self.final=nn.ModuleDict({k:nn.Linear(h,len(schema['classes'][k])) for k in SLOTS})
        self.budget=nn.Linear(h,2);self.pointer=nn.Linear(h,2);self.flags=nn.Linear(h,len(FLAGS));self.remaining=nn.Linear(h,1)
    def forward(self,input_ids,attention_mask,first,last):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        z=self.pool(h[:,0]);p=self.pointer(h);low=-1e4
        return {'cur':{k:m(z) for k,m in self.current.items()},'final':{k:m(z) for k,m in self.final.items()},'budget':self.budget(z),'start':p[:,:,0].masked_fill(~first,low),'end':p[:,:,1].masked_fill(~last,low),'flags':self.flags(z),'remaining':self.remaining(z).squeeze(-1)}

def loss_fn(o,b,multitask=True):
    # Request-level weighting: each request has total weight 1 before batching.
    cur=torch.stack([F.cross_entropy(o['cur'][k],b['cur'][:,i],reduction='none') for i,k in enumerate(SLOTS)]).mean(0)
    budget=F.cross_entropy(o['budget'],b['budget'],reduction='none')
    spans=(F.cross_entropy(o['start'],b['start'],ignore_index=-100,reduction='none')+F.cross_entropy(o['end'],b['end'],ignore_index=-100,reduction='none'))/2
    loss=cur+0.35*budget+0.5*spans
    if multitask:
        fin=torch.stack([F.cross_entropy(o['final'][k],b['final'][:,i],reduction='none') for i,k in enumerate(SLOTS)]).mean(0)
        flags=F.binary_cross_entropy_with_logits(o['flags'],b['flags'],reduction='none').mean(1)
        remaining=F.smooth_l1_loss(o['remaining'],torch.log1p(b['remaining']),reduction='none')
        loss=loss+0.4*fin+0.5*flags+0.15*remaining
    return (loss*b['weight']).sum()/b['weight'].sum().clamp_min(1e-8)

def move(b,device):return {k:v.to(device,non_blocking=True) for k,v in b.items()}
def forward(model,b):return model(**{k:b[k] for k in ('input_ids','attention_mask','first','last')})

def decode(o,maps,rows,schema):
    cur={k:torch.softmax(v.float(),-1).detach().cpu().numpy() for k,v in o['cur'].items()};fin={k:torch.softmax(v.float(),-1).detach().cpu().numpy() for k,v in o['final'].items()}
    flags=torch.sigmoid(o['flags'].float()).detach().cpu().numpy();pres=torch.softmax(o['budget'].float(),-1).detach().cpu().numpy()[:,1]
    st=o['start'].float().detach().cpu().numpy();en=o['end'].float().detach().cpu().numpy();rem=torch.expm1(o['remaining'].float().detach().cpu()).clamp(0,100).numpy();out=[]
    for i,(r,ids) in enumerate(zip(rows,maps)):
        f={k:schema['classes'][k][int(cur[k][i].argmax())] for k in SLOTS};val=None;span=None
        # Decode highest scoring ordered, non-special span, max 10 words.
        if pres[i]>=.5:
            best=-float('inf');null=float(st[i,0]+en[i,0])
            for a,wa in enumerate(ids):
                if wa is None or (a>0 and ids[a-1]==wa):continue
                for b in range(a,len(ids)):
                    wb=ids[b]
                    if wb is None or wb-wa>=10:break
                    if b+1<len(ids) and ids[b+1]==wb:continue
                    score=float(st[i,a]+en[i,b]);v=amount(' '.join(r['words'][wa:wb+1]))
                    if v is not None and score>best:best=score;val=v;span=(wa,wb)
            if best<null:val=None;span=None
        f['max_price']=val
        out.append({'filters':f,'cur':{k:cur[k][i].tolist() for k in SLOTS},'final':{k:fin[k][i].tolist() for k in SLOTS},'flags':dict(zip(FLAGS,map(float,flags[i]))),'remaining':float(rem[i]),'budget_p':float(pres[i]),'span':span})
    return out

@torch.inference_mode()
def predict(model,tok,rows,schema,device,batch_size=64,max_len=128):
    model.eval();c=Collator(tok,max_len,False);result=[]
    for i in range(0,len(rows),batch_size):
        rr=rows[i:i+batch_size];b,m=c(rr);o=forward(model,move(b,device));result.extend(decode(o,m,rr,schema))
    return result

def symbolic(reader,words):return reader.parse(words,final=True)['filters']

def clean(f,schema):
    f=active(f);cat=f.get('category');sz=f.get('size')
    if cat is not None and sz is not None and sz not in schema['size_by_category'].get(cat,[]):f.pop('size',None)
    return f

def matches(p,f):
    return all(int(p['price'])<=v if k=='max_price' else str(p.get(k,'')).lower()==str(v).lower() for k,v in f.items())

def final_resolve(tools,words,pred,reader,schema,mode):
    """Every product is retrieved through tools.search. No product catalogue in inference."""
    n=clean(pred['filters'],schema);s=clean(symbolic(reader,words),schema);q=' '.join(words)
    if mode=='symbolic':f=s
    elif mode=='neural_fallback':
        hits=tools.search(q,n,k=10)
        if hits:return hits[0]['product_id'],n
        f=s
    elif mode=='neural':f=n
    elif mode=='neural_budget_fallback':f={**n,**({'max_price':s['max_price']} if 'max_price' not in n and 'max_price' in s else {})}
    else:
        common={k:v for k,v in n.items() if s.get(k)==v};h=tools.search(q,common,k=20)
        if n==s:return (h[0]['product_id'] if h else None),n
        if len(h)<20:
            a=[p for p in h if matches(p,n)];b=[p for p in h if matches(p,s)]
            prefer=(b,a) if mode=='union_symbolic' else (a,b)
            chosen=next((x for x in prefer if len(x)==1),None)
            if chosen:return chosen[0]['product_id'],(s if chosen is b else n)
            chosen=next((x for x in prefer if x),[])
            return (chosen[0]['product_id'] if chosen else None),(s if chosen is b else n)
        f=s if mode=='union_symbolic' else n
    hits=tools.search(q,f,k=10);return (hits[0]['product_id'] if hits else None),f

def candidate_features(p,pred,words,schema,count):
    x=[]
    for k in SLOTS:
        cs=schema['classes'][k];v=p.get(k) or None;j=cs.index(v) if v in cs else 0
        x.extend([pred['cur'][k][j],pred['final'][k][j],pred['cur'][k][0],pred['final'][k][0]])
    cap=pred['filters'].get('max_price');x.extend([float(cap is not None),float(cap is None or p['price']<=cap),pred['budget_p'],math.log1p(p['price']),len(words),count,pred['remaining']]);x.extend(pred['flags'][k] for k in FLAGS)
    return x

def new_reader(schema):return Reader({k:schema['classes'][k][1:] for k in SLOTS},stage=7)

def early_trigger(p,schema):
    f=clean(p['filters'],schema)
    return 'category' in f and len(f)>=3 and p['flags']['revision_pending']<.5 and all(p['flags']['pending_'+k]<.5 for k in KEYS)

def candidate_rows(req,preds,schema,tools):
    """One fixed speculative search, cache returned rows only. No hindsight action."""
    cache=None; result=[]
    for i,p in enumerate(preds):
        words=req['words'][:i+1];f=clean(p['filters'],schema)
        if cache is None and early_trigger(p,schema):cache=tools.search(' '.join(words),f,k=20)
        if cache is not None and len(cache)<20:
            hits=[a for a in cache if matches(a,f)]
            if hits:
                result.append((i+1,[(a['product_id'],candidate_features(a,p,words,schema,len(hits))) for a in hits]))
    return result

def scored_candidates(rows,risk,cal=None):
    result=[]
    for t,hits in rows:
        pp=risk.predict_proba(np.asarray([f for _,f in hits]))[:,1];j=int(pp.argmax());p=float(pp[j]);cid=hits[j][0]
        if cal is not None:p=float(cal.predict_proba([[math.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))]])[0,1])
        result.append((t,cid,p))
    return result
