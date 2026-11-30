"""Notebook 11: completion-only QLoRA, structured belief and counted policy.
Runtime receives only words so far; target labels are used exclusively offline.
"""
import json, random, math, time, hashlib, os
from pathlib import Path
import numpy as np
import torch
from neural import KEYS, SLOTS, FLAGS, labels_for, canonical, clean, matches, new_reader, final_resolve, read
from experiment10 import load_data, dump, seed_all, save_jsonl
from evaluate import Tools, score_one, summarise
from sklearn.linear_model import LogisticRegression
import pandas as pd

MODES=('neural','union_neural','union_symbolic','neural_fallback','symbolic')
def compact(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def arr(d):return [canonical(d.get(k),k) for k in KEYS]
def system_prompt(schema):
    domains={k:schema['classes'][k][1:] for k in SLOTS}
    return ('You track a shopping request as words arrive. Only use the supplied prefix for current intent. '
            'Return one compact JSON object, no prose. Arrays c and f have 5 entries in order '
            'category,colour,size,brand,max_price. c=current completed constraints; f=best guess of eventual constraints. '
            'Use null for unknown or removed constraints. Use integer rupees for max_price. '
            'u=list of slots likely to be stated or revised later, p=list of incomplete slots now, '
            'r=0/1 future revision likely, q=0/1 correction pending now, n=estimated words remaining (nonnegative integer). '
            'Do not confuse ages or quantities with sizes. Respect replacements and removal. '
            'Allowed categorical values: '+compact(domains)+'. Slot names: '+compact(KEYS)+'.')
def prompt(tok,words,schema):
    return tok.apply_chat_template([{'role':'system','content':system_prompt(schema)}, {'role':'user','content':'Observed prefix: '+ ' '.join(words)}],tokenize=False,add_generation_prompt=True)
def target(r,t):
    d,_,flags,rem=labels_for(r,t); ff=dict(zip(FLAGS,flags))
    return {'c':arr(d),'f':arr(r['filters']),'u':[k for k in KEYS if ff['future_'+k]],'p':[k for k in KEYS if ff['pending_'+k]],'r':ff['future_revision'],'q':ff['revision_pending'],'n':rem}
def sample_rows(reqs,n,seed):
    rng=random.Random(seed);out=[]
    for r in reqs:
        L=len(r['words']); ts={L}
        if n>=2 and L>1:ts.add(rng.randint(1,max(1,L//2)))
        if n>=3 and L>1:ts.add(rng.randint(max(1,L//2),L-1))
        extra=list(set(range(1,L))-ts);rng.shuffle(extra);ts.update(extra[:max(0,n-len(ts))])
        for t in sorted(ts):out.append({'id':r['id'],'t':t,'words':r['words'][:t],'answer':target(r,t)})
    return out

def strict_parse(text,schema):
    # No repair that silently invents missing fields. Any malformed completion routes to symbolic fallback.
    try:
        obj=json.loads(text.strip()); assert isinstance(obj,dict) and set(obj)==set('cfuprqn')
        for a in ('c','f'):
            assert isinstance(obj[a],list) and len(obj[a])==5
            for k,v in zip(KEYS,obj[a]):
                if v is None:continue
                if k=='max_price':assert type(v)==int and 0<v<=10000000
                else:assert isinstance(v,str) and v in schema['classes'][k]
        for a in ('u','p'):
            assert isinstance(obj[a],list) and all(isinstance(k,str) and k in KEYS for k in obj[a]) and len(set(obj[a]))==len(obj[a])
        assert type(obj['r'])==int and obj['r'] in (0,1) and type(obj['q'])==int and obj['q'] in (0,1)
        assert type(obj['n'])==int and 0<=obj['n']<=500
        return {'valid':True,'filters':dict(zip(KEYS,obj['c'])),'forecast':dict(zip(KEYS,obj['f'])),'future':obj['u'],'pending':obj['p'],'revision':obj['r'],'revision_pending':obj['q'],'remaining':obj['n']}
    except (ValueError,TypeError,AssertionError,KeyError):return {'valid':False,'filters':{},'forecast':{},'future':[],'pending':[],'revision':1,'revision_pending':1,'remaining':0}

def encode_row(tok,row,schema,max_len):
    p=tok(prompt(tok,row['words'],schema),add_special_tokens=False)['input_ids']
    a=tok(compact(row['answer']),add_special_tokens=False)['input_ids']+[tok.eos_token_id]
    ids=p+a
    if len(ids)>max_len:raise ValueError(f'{row["id"]}: {len(ids)} tokens exceeds {max_len}; raise max_len (no truncation)')
    return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':[-100]*len(p)+a}
class PadCompletion:
    def __init__(self,pad):self.pad=pad
    def __call__(self,rows):
        m=math.ceil(max(len(r['input_ids']) for r in rows)/8)*8;out={}
        for k,pad in [('input_ids',self.pad),('attention_mask',0),('labels',-100)]:out[k]=torch.tensor([r[k]+[pad]*(m-len(r[k])) for r in rows],dtype=torch.long)
        return out

def load_model(cfg,train=True,adapter=None):
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,PeftModel
    assert torch.cuda.is_available(),'Enable GPU accelerator in Kaggle.'
    assert cfg['model'] in ('Qwen/Qwen3-4B-Instruct-2507','Qwen/Qwen2.5-7B-Instruct','Qwen/Qwen2.5-3B-Instruct'), 'Use a tested prompt-family configuration.'
    dtype=torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 else torch.float16
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg.get('revision') or 'main',use_fast=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model=AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg.get('revision') or 'main',quantization_config=q,device_map={'':0},torch_dtype=dtype,attn_implementation='sdpa')
    if train:
        model.config.use_cache=False
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
        model=get_peft_model(model,LoraConfig(r=cfg['rank'],lora_alpha=2*cfg['rank'],lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
        model.print_trainable_parameters()
    elif adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
    return model,tok,dtype

def fit(model,tok,dtype,schema,parts,cfg,out):
    from transformers import Trainer,TrainingArguments
    seed_all(cfg['seed']);out=Path(out)
    train=sample_rows(parts['fit'],cfg['prefixes_per_request'],cfg['seed']);val=sample_rows(parts['validation'],2,cfg['seed']+1)
    train=[encode_row(tok,r,schema,cfg['max_len']) for r in train];val=[encode_row(tok,r,schema,cfg['max_len']) for r in val]
    dump(out/'training_data_audit.json',{'train_examples':len(train),'validation_examples':len(val),'max_train_tokens':max(len(r['input_ids']) for r in train),'max_val_tokens':max(len(r['input_ids']) for r in val),'train_requests':len(parts['fit'])})
    args=TrainingArguments(output_dir=str(out/'checkpoints'),num_train_epochs=cfg['epochs'],max_steps=cfg['max_steps'],per_device_train_batch_size=cfg['batch'],per_device_eval_batch_size=1,gradient_accumulation_steps=cfg['grad_accum'],learning_rate=cfg['lr'],warmup_ratio=.05,lr_scheduler_type='cosine',optim='paged_adamw_8bit',weight_decay=.01,max_grad_norm=1.,logging_steps=25,eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},report_to='none',remove_unused_columns=False,seed=cfg['seed'],prediction_loss_only=True,eval_accumulation_steps=1,dataloader_num_workers=0)
    trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=val,data_collator=PadCompletion(tok.pad_token_id))
    trainer.train(resume_from_checkpoint=cfg.get('resume') or None);trainer.save_model(str(out/'adapter'));tok.save_pretrained(out/'adapter');dump(out/'training_history.json',trainer.state.log_history)
    return trainer

@torch.inference_mode()
def generate(model,tok,schema,words,cfg):
    model.eval();model.config.use_cache=True;tok.padding_side='left';out=[]
    for i in range(0,len(words),cfg['gen_batch']):
        text=[prompt(tok,w,schema) for w in words[i:i+cfg['gen_batch']]]
        b=tok(text,padding=True,add_special_tokens=False,return_tensors='pt').to(model.device)
        if b.input_ids.shape[1]>cfg['max_len']:raise ValueError('Inference prompt exceeds max_len')
        start=time.perf_counter();g=model.generate(**b,do_sample=False,max_new_tokens=cfg['max_new_tokens'],pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True);torch.cuda.synchronize();elapsed=time.perf_counter()-start
        generated=tok.batch_decode(g[:,b.input_ids.shape[1]:],skip_special_tokens=True)
        for s in generated:out.append({**strict_parse(s,schema),'raw':s,'batch_amortized_seconds':elapsed/len(generated)})
    return out

def eligible(words,reader,schema,cfg):
    if len(words)<cfg['min_probe_words']:return False
    d=reader.parse(words,final=False);f=clean(d['filters'],schema)
    return 'category' in f and len(f)>=3 and not d['revision_pending'] and not d['pending_slots']
def probe_at(words,reader,schema,cfg):
    # At most one probe, determined solely by observed prefixes. Last word is eligible too (zero earliness).
    for t in range(1,len(words)+1):
        if eligible(words[:t],reader,schema,cfg):return t
    return None

def resolve(tools,words,p,reader,schema,mode):
    if not p['valid']:mode='symbolic'
    cid,f=final_resolve(tools,words,p,reader,schema,mode)
    # Count any fallback. No product IDs are available outside tools.search.
    if cid is None and mode!='symbolic':cid,f=final_resolve(tools,words,p,reader,schema,'symbolic')
    return cid,f

def one_candidate(tools,words,p,reader,schema):
    if not p['valid'] or p['revision_pending'] or p['pending']:return None
    f=clean(p['filters'],schema);s=clean(reader.parse(words,final=False)['filters'],schema)
    if 'category' not in f or len(f)<3:return None
    # Search only shared evidence; exclude truncated result sets rather than assume completeness.
    common={k:v for k,v in f.items() if s.get(k)==v}
    if 'category' not in common or len(common)<2:return None
    h=tools.search(' '.join(words),common,k=20)
    if len(h)>=20:return None
    nn=[a for a in h if matches(a,f)];ss=[a for a in h if matches(a,s)]
    if len(nn)!=1 or len(ss)!=1 or nn[0]['product_id']!=ss[0]['product_id']:return None
    a=nn[0];future=clean(p['forecast'],schema);x=[len(words),len(common),len(f),len(s),len(h),p['remaining'],len(p['future']),p['revision'],int(matches(a,future)),int(f==future),int(s==f)]
    x += [int(k in f) for k in KEYS]+[int(k in p['future']) for k in KEYS]+[int(k in future and matches(a,{k:future[k]})) for k in KEYS]
    return a['product_id'],x

def infer_requests(model,tok,reqs,schema,cfg,probes=True):
    rd=new_reader(schema);ts=[probe_at(r['words'],rd,schema,cfg) if probes else None for r in reqs]
    final=generate(model,tok,schema,[r['words'] for r in reqs],cfg);unique=[i for i,t in enumerate(ts) if t is not None and t!=len(reqs[i]['words'])]
    pr=generate(model,tok,schema,[reqs[i]['words'][:ts[i]] for i in unique],cfg) if unique else []
    early={i:p for i,p in zip(unique,pr)};return [{'final':p,'t':t,'early':(p if t==len(r['words']) else early.get(i)) if t else None} for i,(r,p,t) in enumerate(zip(reqs,final,ts))]

def risk_data(reqs,preds,schema):
    rd=new_reader(schema);X=[];y=[]
    for r,p in zip(reqs,preds):
        if p['t'] is None:continue
        a=one_candidate(Tools(),r['words'][:p['t']],p['early'],rd,schema)
        if a is not None:X.append(a[1]);y.append(int(a[0]==r['target']))
    return X,y

def risk_fit(reqs,preds,schema,calreq,calpred):
    x,y=risk_data(reqs,preds,schema);cx,cy=risk_data(calreq,calpred,schema)
    info={'fit_rows':len(y),'fit_wrong':len(y)-sum(y),'cal_rows':len(cy),'cal_wrong':len(cy)-sum(cy)}
    if len(set(y))<2 or len(set(cy))<2:return None,None,{**info,'status':'degenerate; no early commitment selected'}
    model=LogisticRegression(max_iter=1000).fit(x,y);z=model.decision_function(cx).reshape(-1,1);cal=LogisticRegression(max_iter=1000).fit(z,cy)
    return model,cal,{**info,'status':'fitted'}
def prob(risk,cal,x):return float(cal.predict_proba(risk.decision_function([x]).reshape(-1,1))[0,1])

def records(reqs,preds,schema,mode,risk=None,cal=None,threshold=None):
    rd=new_reader(schema);out=[]
    for r,p in zip(reqs,preds):
        tools=Tools();commits=[];q=None
        if threshold is not None and risk is not None and cal is not None and p['t'] is not None:
            a=one_candidate(tools,r['words'][:p['t']],p['early'],rd,schema)
            if a:
                q=prob(risk,cal,a[1]);
                if q>=threshold:commits=[(p['t'],a[0])]
        cid,f=resolve(tools,r['words'],p['final'],rd,schema,mode)
        z=score_one(r,commits,cid or (commits[0][1] if commits else None),tools.searches,f);z.update(valid_json=p['final']['valid'],probe_t=p['t'],commit_confidence=q,raw_final=p['final'].get('raw',''));out.append(z)
    return out

def select(parts,pred,schema,out):
    rows=[{'mode':m,**summarise(records(parts['validation'],pred['validation'],schema,m))} for m in MODES];pd.DataFrame(rows).to_csv(out/'routing_selection.csv',index=False);mode=max(rows,key=lambda r:(r['score'],-r['searches']))['mode']
    risk,cal,info=risk_fit(parts['risk_fit'],pred['risk_fit'],schema,parts['calibration_fit'],pred['calibration_fit']);dump(out/'risk_fit.json',info)
    rows=[{'threshold':t,**summarise(records(parts['policy_select'],pred['policy_select'],schema,mode,risk,cal,t))} for t in [None]+([.90,.95,.97,.98,.99,.995] if risk is not None else [])]
    pd.DataFrame(rows).to_csv(out/'policy_selection.csv',index=False);valid=[r for r in rows if r['wrong_commits']==0 and r['accuracy']>=rows[0]['accuracy']];threshold=max(valid,key=lambda r:(r['score'],-r['searches']))['threshold']
    dump(out/'selection.json',{'mode':mode,'threshold':threshold,'selection':'validation routing; disjoint risk fitting, calibration and policy selection; no test selection'});return mode,risk,cal,threshold

def diagnostics(reqs,preds):
    rows=[];forecast=[]
    for r,p in zip(reqs,preds):
        gold=arr(r['filters']);n=p['final'];raw=arr(n['filters']);rows.append([n['valid']]+[bool(n['valid'] and a==b) for a,b in zip(gold,raw)])
        if p['t'] is not None and 'events' in r:
            g=target(r,p['t']);a=p['early'];forecast.append({'valid':a['valid'],'cur_joint':a['valid'] and arr(a['filters'])==g['c'],'final_joint':a['valid'] and arr(a['forecast'])==g['f'],'future_exact':a['valid'] and set(a['future'])==set(g['u']),'revision_correct':a['valid'] and a['revision']==g['r'],'remaining_abs_error':abs(a['remaining']-g['n']) if a['valid'] else None})
    a=np.array(rows);res={'valid_json':float(a[:,0].mean()),'raw_joint':float(a[:,1:].all(1).mean()),'final_batch_amortized_seconds_mean':float(np.mean([p['final'].get('batch_amortized_seconds',0.) for p in preds])),**{k:float(a[:,i+1].mean()) for i,k in enumerate(KEYS)}}
    if forecast:
        df=pd.DataFrame(forecast);res.update({'probe_count':len(df),**{'probe_'+k:float(df[k].mean()) if df[k].notna().any() else None for k in df.columns}})
    return res

def evaluate_splits(model,tok,schema,cfg,root,out,mode,risk,cal,threshold):
    root=Path(root);manifest=json.loads((root/'fresh/frozen_manifest.json').read_text())
    for name in ('core.jsonl','paired.jsonl'):assert hashlib.sha256((root/'fresh'/name).read_bytes()).hexdigest()==manifest['sha256'][name]
    splits={'synthetic_test':root/'synthetic/test.jsonl','synthetic_stress':root/'synthetic/stress.jsonl','fresh_core':root/'fresh/core.jsonl','fresh_paired':root/'fresh/paired.jsonl','public_dev':root/'starter/dev.jsonl'};metrics=[];diag=[];family=[]
    for split,path in splits.items():
        reqs=read(path);pred=infer_requests(model,tok,reqs,schema,cfg,probes=True);save_jsonl(out/(split+'_predictions.jsonl'),[{'id':r['id'],**p} for r,p in zip(reqs,pred)])
        diag.append(dict(split=split,**diagnostics(reqs,pred)))
        for label,m,th in [('slm_with_fallback','neural',None),('selected_final',mode,None),('selected_policy',mode,threshold)]:
            z=records(reqs,pred,schema,m,risk,cal,th);row=dict(split=split,policy=label,**summarise(z));metrics.append(row);save_jsonl(out/(split+'_'+label+'.jsonl'),z);print(row,flush=True)
            if split.startswith('fresh') and label=='selected_policy':
                groups={}
                for r,a in zip(reqs,z):groups.setdefault(r.get('family','paired'),[]).append(a)
                family.extend(dict(split=split,family=k,**summarise(v)) for k,v in groups.items())
        for fn,data in [('policy_metrics',metrics),('semantic_metrics',diag),('fresh_family_metrics',family)]:pd.DataFrame(data).to_csv(out/(fn+'.csv'),index=False)
    return pd.DataFrame(metrics)
