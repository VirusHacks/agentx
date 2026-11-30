"""Train and evaluate Notebook 10. Run via notebook cells; data is provided in input ZIP."""
import os, time, json, random, hashlib, shutil, math, gc
from pathlib import Path
import numpy as np, pandas as pd, torch, joblib
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader
from neural import *
from evaluate import Tools, score_one, summarise, run

MODES=('neural','neural_budget_fallback','neural_fallback','union_neural','union_symbolic','symbolic')

def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda v:v.item() if hasattr(v,'item') else str(v)),encoding='utf-8')
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def load_data(root,seed=42,risk_n=200,train_limit=None):
    root=Path(root);schema=schema_from_catalogue(root/'starter/catalogue.csv')
    train=read(root/'synthetic/train.jsonl');compact=read(root/'synthetic/train_compact.jsonl');r=random.Random(seed);ids=[x['id'] for x in train];r.shuffle(ids)
    if train_limit:ids=ids[:train_limit]
    if len(ids)<=risk_n:raise ValueError('train_limit must exceed risk_n')
    risk_ids=set(ids[:risk_n]);fit_ids=set(ids[risk_n:]);fit=[x for x in train if x['id'] in fit_ids]+[x for x in compact if x['parent_id'] in fit_ids];risk=[x for x in train if x['id'] in risk_ids]
    val=read(root/'synthetic/validation.jsonl');cal=read(root/'synthetic/calibration.jsonl');r.shuffle(cal);mid=len(cal)//2
    parts={'fit':fit,'risk_fit':risk,'validation':val,'calibration_fit':cal[:mid],'policy_select':cal[mid:]}
    # Freeze grouping before model selection. No target ID or future information is in the tokenizer input.
    groups=[{x.get('parent_id',x['id']) for x in p} for p in parts.values()]
    assert sum(map(len,groups))==len(set.union(*groups)), 'Split leakage'
    return schema,parts

def training_examples(parts,schema):return {k:make_examples(parts[k],schema) for k in ('fit','validation')}

def train_model(cfg,schema,examples,out,multitask=True):
    from transformers import AutoTokenizer,AutoModel,get_linear_schedule_with_warmup
    seed_all(cfg['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');name='multitask' if multitask else 'perception_only';folder=Path(out)/name;folder.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(cfg['backbone'],use_fast=True);assert tok.is_fast,'A fast tokenizer is required for budget span alignment.'
    # Audit full observed sequences before truncation.
    for key in ('fit','validation'):
        full=[e['words'] for e in examples[key] if e['remaining']==0]
        lens=[len(a) for i in range(0,len(full),128) for a in tok(full[i:i+128],is_split_into_words=True,truncation=False)['input_ids']]
        print(key,'longest token sequence:',max(lens),flush=True)
        if max(lens)>cfg['max_len']:raise ValueError('Increase max_len; training sequences would be truncated')
    enc=AutoModel.from_pretrained(cfg['backbone']);model=MultiTask(enc,schema).to(device)
    if cfg.get('freeze_encoder',False):
        for p in model.encoder.parameters():p.requires_grad=False
    coll=Collator(tok,cfg['max_len']);g=torch.Generator().manual_seed(cfg['seed']);train=DataLoader(PrefixDataset(examples['fit']),batch_size=cfg['batch_size'],shuffle=True,collate_fn=coll,num_workers=0,pin_memory=device.type=='cuda',generator=g);val=DataLoader(PrefixDataset(examples['validation']),batch_size=cfg['eval_batch_size'],collate_fn=coll,num_workers=0,pin_memory=device.type=='cuda')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=.01);acc=cfg['grad_accum'];steps=math.ceil(len(train)/acc)*cfg['epochs'];sched=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=max(1,int(.06*steps)),num_training_steps=steps)
    amp=device.type=='cuda';bf16=amp and torch.cuda.is_bf16_supported();dtype=torch.bfloat16 if bf16 else torch.float16;scaler=torch.amp.GradScaler('cuda',enabled=amp and not bf16)
    best=float('inf');history=[];tok.save_pretrained(folder/'tokenizer');model.encoder.config.save_pretrained(folder/'encoder_config');dump(folder/'schema.json',schema);dump(folder/'config.json',cfg)
    for epoch in range(cfg['epochs']):
        model.train();optimizer.zero_grad(set_to_none=True);total=weight=0.;t0=time.time()
        for j,(raw,_) in enumerate(train):
            b=move(raw,device);div=min(acc,len(train)-(j//acc)*acc)
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp):loss=loss_fn(forward(model,b),b,multitask)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            scaler.scale(loss/div).backward()
            if (j+1)%acc==0 or j+1==len(train):
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale()>=old_scale:sched.step()
            w=float(raw['weight'].sum());total+=float(loss.detach())*w;weight+=w
            if (j+1)%200==0:print(name,epoch+1,j+1,'/',len(train),'loss',round(total/weight,4),flush=True)
        model.eval();v=vw=0.
        with torch.inference_mode():
            for raw,_ in val:
                b=move(raw,device)
                with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp):l=loss_fn(forward(model,b),b,multitask)
                w=float(raw['weight'].sum());v+=float(l)*w;vw+=w
        row={'epoch':epoch+1,'train_loss':total/weight,'val_loss':v/vw,'seconds':time.time()-t0};history.append(row);print(name,row,flush=True);pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        if row['val_loss']<best:
            best=row['val_loss'];torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/'weights.pt')
    model.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True));model.eval();return model,tok,device,folder

def inference_bundle(folder,device=None):
    from transformers import AutoConfig,AutoModel,AutoTokenizer
    folder=Path(folder);schema=json.loads((folder/'schema.json').read_text());cfg=json.loads((folder/'config.json').read_text());device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'));tok=AutoTokenizer.from_pretrained(folder/'tokenizer',use_fast=True,local_files_only=True);encoder=AutoModel.from_config(AutoConfig.from_pretrained(folder/'encoder_config',local_files_only=True));model=MultiTask(encoder,schema);model.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True));return model.to(device).eval(),tok,schema,cfg,device

def replay(model,tok,reqs,schema,cfg,device,all_prefix=True):
    flat=[];counts=[]
    for r in reqs:
        ts=range(1,len(r['words'])+1) if all_prefix else [len(r['words'])];flat.extend({'words':r['words'][:t]} for t in ts);counts.append(len(ts))
    p=predict(model,tok,flat,schema,device,cfg['eval_batch_size'],cfg['max_len']);out=[];j=0
    for n in counts:out.append(p[j:j+n]);j+=n
    assert j==len(p);return out

def metrics(reqs,preds,schema,multitask=True):
    final=[];prefix=[];forecast_y=[];forecast_p=[];weights=[];mae=[];fweight=[]
    for r,pp in zip(reqs,preds):
        gold={k:canonical(r['filters'].get(k),k) for k in KEYS};f=pp[-1]['filters'];final.append([f.get(k)==gold[k] for k in KEYS])
        if 'events' not in r or len(pp)!=len(r['words']):continue
        row=[]
        for t,p in enumerate(pp,1):
            d,_,flags,remain=labels_for(r,t);row.append([p['filters'].get(k)==d[k] for k in KEYS]);forecast_y.append(flags);forecast_p.append([p['flags'][k] for k in FLAGS]);weights.append(1/len(pp));mae.append(abs(p['remaining']-remain));fweight.append(1/len(pp))
        a=np.asarray(row);prefix.append(list(a.mean(0))+[a.all(1).mean()])
    a=np.asarray(final);slots=[{'scope':'final','slot':k,'accuracy':float(a[:,i].mean())} for i,k in enumerate(KEYS)]+[{'scope':'final','slot':'joint','accuracy':float(a.all(1).mean())}]
    if prefix:
        b=np.mean(prefix,axis=0);slots.extend({'scope':'prefix_request_weighted','slot':k,'accuracy':float(b[i])} for i,k in enumerate(KEYS+('joint',)))
    forecasts=[]
    if forecast_y and multitask:
        y=np.array(forecast_y);p=np.array(forecast_p);w=np.asarray(weights)
        for i,k in enumerate(FLAGS):
            z=y[:,i];v=p[:,i];both=len(np.unique(z))==2;forecasts.append({'task':k,'brier':brier_score_loss(z,v,sample_weight=w),'auroc':roc_auc_score(z,v,sample_weight=w) if both else None,'average_precision':average_precision_score(z,v,sample_weight=w) if both else None,'f1':f1_score(z,v>=.5,sample_weight=w,zero_division=0)})
        forecasts.append({'task':'remaining_words','mae':float(np.average(mae,weights=fweight))})
    return slots,forecasts

def resolve_rows(reqs,preds,schema,mode):
    reader=new_reader(schema);res=[]
    for r,pp in zip(reqs,preds):
        tools=Tools();f,reported=final_resolve(tools,r['words'],pp[-1],reader,schema,mode);res.append(score_one(r,[],f,tools.searches,reported))
    return res

def select_mode(reqs,preds,schema,out):
    rows=[{'mode':m,**summarise(resolve_rows(reqs,preds,schema,m))} for m in MODES];pd.DataFrame(rows).to_csv(Path(out)/'validation_routing.csv',index=False);return max(rows,key=lambda r:(r['score'],-r['searches']))['mode']

def fit_risk(reqs,preds,schema):
    X=[];y=[];weight=[]
    for r,p in zip(reqs,preds):
        rows=candidate_rows(r,p,schema,Tools());flat=[(cid,x) for _,hs in rows for cid,x in hs]
        for cid,x in flat:X.append(x);y.append(int(cid==r['target']));weight.append(1/max(1,len(flat)))
    if len(set(y))<2:return None,{'rows':len(y),'positive':sum(y),'status':'degenerate; final only'}
    w=np.array(weight);w=w/w.mean();model=LogisticRegression(max_iter=1000,C=1.0).fit(X,y,sample_weight=w);return model,{'rows':len(y),'positive':sum(y),'negative':len(y)-sum(y),'status':'fitted'}

def fit_cal(reqs,preds,schema,risk):
    if risk is None:return None
    x=[];y=[];w=[]
    for r,p in zip(reqs,preds):
        ss=scored_candidates(candidate_rows(r,p,schema,Tools()),risk)
        for _,cid,q in ss:
            q=np.clip(q,1e-6,1-1e-6);x.append([math.log(q/(1-q))]);y.append(int(cid==r['target']));w.append(1/len(ss))
    if len(set(y))<2:return None
    w=np.array(w);return LogisticRegression(C=1.0,max_iter=1000).fit(x,y,sample_weight=w/w.mean())

def policy_records(reqs,preds,schema,mode,risk,cal,threshold):
    reader=new_reader(schema);out=[]
    for r,p in zip(reqs,preds):
        tools=Tools();commits=[];last_risk=None
        if threshold is not None and risk is not None and cal is not None:
            rows=candidate_rows(r,p,schema,tools);ss=scored_candidates(rows,risk,cal)
            for t,cid,pr in ss:
                if pr>=threshold:
                    commits=[(t,cid)];last_risk=pr;break
        final,reported=final_resolve(tools,r['words'],p[-1],reader,schema,mode);z=score_one(r,commits,final or (commits[-1][1] if commits else None),tools.searches,reported);z['commit_confidence']=last_risk;out.append(z)
    return out

def select_policy(reqs,preds,schema,mode,risk,cal,out):
    rows=[];thresholds=[None]+([.90,.95,.97,.98,.99,.995,.999] if risk is not None and cal is not None else [])
    for t in thresholds:rows.append({'threshold':t,**summarise(policy_records(reqs,preds,schema,mode,risk,cal,t))})
    pd.DataFrame(rows).to_csv(Path(out)/'policy_selection.csv',index=False);eligible=[r for r in rows if r['wrong_commits']==0 and r['accuracy']>=rows[0]['accuracy']];chosen=max(eligible,key=lambda r:(r['score'],-r['searches']));return chosen['threshold'],rows

def risk_diagnostics(reqs,preds,schema,risk,cal):
    if risk is None or cal is None:return {'status':'unavailable'}
    yy=[];pp=[];w=[]
    for r,p in zip(reqs,preds):
        rows=scored_candidates(candidate_rows(r,p,schema,Tools()),risk,cal)
        for _,cid,q in rows:yy.append(int(cid==r['target']));pp.append(q);w.append(1/len(rows))
    if not yy:return {'status':'no candidates'}
    return {'status':'measured','prefixes':len(yy),'brier':brier_score_loss(yy,pp,sample_weight=w),'auroc':roc_auc_score(yy,pp,sample_weight=w) if len(set(yy))==2 else None}

def save_jsonl(path,rows):
    with open(path,'w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,default=lambda v:v.item() if hasattr(v,'item') else str(v))+'\n')

def evaluate_all(model,tok,device,schema,cfg,folder,root,parts,multitask=True):
    # First choose routing on validation only; risk fit and calibration are separate from encoder fit.
    folder=Path(folder);root=Path(root);v=replay(model,tok,parts['validation'],schema,cfg,device);mode=select_mode(parts['validation'],v,schema,folder);risk=cal=None;threshold=None
    if multitask:
        rf=replay(model,tok,parts['risk_fit'],schema,cfg,device);risk,info=fit_risk(parts['risk_fit'],rf,schema);dump(folder/'risk_fit_summary.json',info);del rf
        ca=replay(model,tok,parts['calibration_fit'],schema,cfg,device);cal=fit_cal(parts['calibration_fit'],ca,schema,risk);del ca
        sel=replay(model,tok,parts['policy_select'],schema,cfg,device);threshold,sweep=select_policy(parts['policy_select'],sel,schema,mode,risk,cal,folder);del sel
    dump(folder/'selection.json',{'mode':mode,'threshold':threshold,'routing_basis':'validation official score; then fewer searches','policy_basis':'separate policy selection subset; zero observed wrong commits and no final accuracy regression','multitask':multitask});joblib.dump({'risk':risk,'cal':cal},folder/'risk.joblib')
    # Evaluation labels are opened only after selection. These files are not loaded by the exported Agent.
    manifest=json.loads((root/'fresh/frozen_manifest.json').read_text())
    for f in ('core.jsonl','paired.jsonl'):
        assert hashlib.sha256((root/'fresh'/f).read_bytes()).hexdigest()==manifest['sha256'][f],f
    datasets={'validation':parts['validation'],'synthetic_test':read(root/'synthetic/test.jsonl'),'synthetic_stress':read(root/'synthetic/stress.jsonl'),'fresh_core':read(root/'fresh/core.jsonl'),'fresh_paired':read(root/'fresh/paired.jsonl'),'public_dev':read(root/'starter/dev.jsonl')}
    policy_metrics=[];slot_metrics=[];forecast_metrics=[];risk_metrics=[];families=[]
    for split,reqs in datasets.items():
        pp=v if split=='validation' else replay(model,tok,reqs,schema,cfg,device)
        sm,fm=metrics(reqs,pp,schema,multitask);slot_metrics.extend(dict(split=split,**r) for r in sm);forecast_metrics.extend(dict(split=split,**r) for r in fm)
        for name,th in [('final_only',None),('selected',threshold)]:
            z=policy_records(reqs,pp,schema,mode,risk,cal,th);policy_metrics.append({'split':split,'policy':name,**summarise(z)});save_jsonl(folder/f'{split}_{name}.jsonl',z)
            if name=='selected' and split.startswith('fresh'):
                by={}
                for r,a in zip(reqs,z):by.setdefault(r.get('family','paired'),[]).append(a)
                families.extend(dict(split=split,family=k,**summarise(a)) for k,a in by.items())
        if multitask:risk_metrics.append(dict(split=split,**risk_diagnostics(reqs,pp,schema,risk,cal)))
        print(split,policy_metrics[-1],flush=True)
    for fn,data in [('policy_metrics',policy_metrics),('slot_metrics',slot_metrics),('forecast_metrics',forecast_metrics),('candidate_risk_metrics',risk_metrics),('fresh_family_metrics',families)]:pd.DataFrame(data).to_csv(folder/(fn+'.csv'),index=False)
    return pd.DataFrame(policy_metrics)
