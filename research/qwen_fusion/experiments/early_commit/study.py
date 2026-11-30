"""Fit on risk_fit, calibrate on calibration_fit, select on policy_select only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
from benchmark import (MemoCore,run_policy,save_run,historical_for,reference_for,DEFAULT_POLICIES,
                       threadpool_limits,evaluate,slm11)
from inputs import ROOT,RUNTIME,DIAGNOSTIC,load,write,jsonl,runtime_hashes,digest,ARCHIVE
from policy import EventGate,probability
from final_agent import intersect


def collect(core,requests):
    records=[]
    for i,r in enumerate(requests):
        gate=EventGate(interval=2)
        for t in range(6,len(r['words'])+1):
            w=r['words'][:t]
            if not slm11.eligible(w,core.reader,core.schema,{'min_probe_words':6}):continue
            st=core.state(w);s=st[2]
            signature=(tuple(sorted(s['a'].items())),tuple(sorted(s['b'].items())),s['pending'],s['revisions'],w[-1].lower().strip('.,!?') in ('please','thanks','thank','you','bas'))
            if not gate.ready(t,signature,core.engine.eligible(s)):continue
            pre,ys=core.early_features(w,st)
            tools=evaluate.Tools();f=intersect(s['a'],s['b']);hits=tools.search(' '.join(w),f,k=64)
            candidate=core.engine.candidate(s,(f,hits)) if len(hits)<64 else None
            post=core.engine.post(s,pre,ys,(f,hits),candidate) if candidate else None
            records.append({'id':r['id'],'t':t,'pre':pre.tolist(),'post':post.tolist() if post is not None else None,
                            'correct':int(candidate is not None and candidate['product_id']==r['target'])})
        if (i+1)%25==0:print(f'Collected prefixes: {i+1}/{len(requests)}, rows={len(records)}',flush=True)
    return records


def fit(records,field):
    records=[r for r in records if r[field] is not None]
    if len({r['correct'] for r in records})<2:raise ValueError('Cannot fit risk model without both correct and incorrect candidates')
    count=Counter(r['id'] for r in records)
    # A long request should not dominate just because it exposes more prefixes.
    weight=np.asarray([1/count[r['id']] for r in records]);weight*=len(records)/weight.sum()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000,random_state=42))
    model.fit([r[field] for r in records],[r['correct'] for r in records],logisticregression__sample_weight=weight)
    return model


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    before=runtime_hashes();parts,pred=load();core=MemoCore();old=joblib.load(RUNTIME/'controllers.joblib')
    with threadpool_limits(limits=1):
        training=collect(core,parts['risk_fit']);jsonl(out/'risk_fit_prefixes.jsonl',training)
        core.clear();calibration=collect(core,parts['calibration_fit']);jsonl(out/'calibration_prefixes.jsonl',calibration)
        models={**old,'pre':fit(training,'pre'),'post':fit(training,'post'),'cal':None}
        cal=[r for r in calibration if r['post'] is not None]
        raw=np.asarray([probability(models['post'],r['post']) for r in cal])
        targets=[r['correct'] for r in cal]
        if len(set(targets))<2:raise ValueError('Calibration has no negative candidate examples')
        counts=Counter(r['id'] for r in cal);weights=np.asarray([1/counts[r['id']] for r in cal]);weights*=len(cal)/weights.sum()
        models['cal']=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000,random_state=42))
        models['cal'].fit(raw.reshape(-1,1),targets,logisticregression__sample_weight=weights)
        joblib.dump(models,out/'controllers.joblib')
        audit={'risk_fit_requests':len(parts['risk_fit']),'calibration_requests':len(parts['calibration_fit']),
               'training_prefixes':len(training),'training_candidates':sum(r['post'] is not None for r in training),
               'training_wrong_candidates':sum(r['post'] is not None and not r['correct'] for r in training),
               'calibration_candidates':len(cal),'calibration_wrong_candidates':len(cal)-sum(targets),
               'calibration_brier_raw':brier_score_loss(targets,raw),
               'calibration_brier_fitted':brier_score_loss(targets,models['cal'].predict_proba(raw.reshape(-1,1))[:,1]),
               'note':'Calibration-set fit diagnostics, not out-of-sample calibration evidence.'}
        write(out/'training_audit.json',audit);print(audit,flush=True)
        # Grid is declared before policy_select scoring; diagnostic results do not change it.
        options={'wait':{'mode':'wait'}}
        for full in (False,True):
            for pre in (.3,.7):
                for post in (.90,.95,.98,.995):
                    name=f'event_full{int(full)}_pre{pre}_post{post}'
                    options[name]={'mode':'event','full_slots':full,'pre':pre,'post':post,'interval':2,'max_searches':2}
        write(out/'candidate_policies.json',options)
        core.clear();selection=[]
        for name,config in options.items():
            rr,s,obs=run_policy(core,models,parts['policy_select'],pred['policy_select'],config)
            save_run(out,'policy_select',name,parts['policy_select'],rr,s,obs)
            selection.append({'policy':name,**s})
        wait=next(r for r in selection if r['policy']=='wait')
        acceptable=[r for r in selection if r['wrong_commits']==0 and r['accuracy']>=wait['accuracy']]
        chosen=max(acceptable,key=lambda r:(r['score'],-r['searches'],r['policy']=='wait'))['policy']
        active=max((r for r in selection if r['policy']!='wait'),key=lambda r:r['score'])['policy']
        write(out/'selection.json',{'selected':chosen,'config':options[chosen],'best_active_diagnostic':active,
                                   'basis':'policy_select only: zero observed wrong commits, no accuracy regression, highest official score; WAIT wins ties'})
        write(out/'policy_selection.json',selection)
        write(out/'selected_policy.json',{'selected':options[chosen]})
        configs={'wait':(old,{'mode':'wait'}),'single_safe':(old,DEFAULT_POLICIES['single_safe']),
                 'reconsider_old':(old,DEFAULT_POLICIES['reconsider_safe']),
                 'retrained_selected':(models,options[chosen]),'retrained_active_diagnostic':(models,options[active])}
        summary=[];parity=[]
        for name in ('validation',*DIAGNOSTIC):
            core.clear();reqs=parts[name]
            for label,(bundle,config) in configs.items():
                rr,s,obs=run_policy(core,bundle,reqs,pred.get(name),config,archived=historical_for(name))
                save_run(out,name,label,reqs,rr,s,obs);summary.append({'dataset':name,'policy':label,**s})
                if label=='wait' and name in DIAGNOSTIC:
                    previous={r['id']:r for r in reference_for(name)}
                    fields=('final','score','commits','searches','wrong_commits')
                    bad=[r['id'] for r in rr if any(r[k]!=previous[r['id']][k] for k in fields)]
                    parity.append({'dataset':name,'requests':len(rr),'mismatches':bad})
                    if bad:raise ValueError('Frozen WAIT baseline mismatch: '+str(parity[-1]))
                write(out/'summary.json',summary)
        write(out/'baseline_parity.json',parity)
    if runtime_hashes()!=before:raise RuntimeError('Frozen runtime changed')
    write(out/'manifest.json',{'runtime_hashes':before,'runtime_unchanged':True,'input_archive_sha256':digest(ARCHIVE),
                              'datasets':{k:{'requests':len(v),'ids':[r['id'] for r in v]} for k,v in parts.items()},
                              'selected_before_diagnostics':chosen,'gpu_inference':False})
    print('Study complete:',out,flush=True)

if __name__=='__main__':main()
